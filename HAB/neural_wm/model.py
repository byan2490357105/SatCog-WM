"""Lightweight (<10M) Two-Layer Hydro-Buoyancy JEPA/RSSM World Model for SatHAB-WM.

Domain-specific inductive biases tailored to the cyanobacterial vertical migration paradox:
  1. Cloud + Wind-Mixing Dual-Gated FiLM Encoder (`CloudWindGatedEncoder`):
     - Under cloud occlusion or strong SAR wind mixing (W > W_crit), surface optical FAI becomes
       blind to subsurface biomass B_sub. Separating `surf_vis` from subsurface latent updates
       prevents zeroed surface FAI from erasing hidden subsurface memory z_sub.
  2. Two-Layer Vertical-Buoyancy & Two-Speed Advection Transition (`VerticalBuoyancyAdvectionTransition`):
     - Splits latent state z (64 ch) into z_surf (32 ch) and z_sub (32 ch).
     - Explicit learned vertical exchange gate driven by (met_vec, static_feat) models wind-mixing
       downward transfer vs. warm-calm gas-vesicle surfacing.
     - Differentiable F.grid_sample two-speed horizontal advection: surface scum drifts faster and
       is blocked by floating boom curtains (`action[:, 1:2]`), while subsurface lags and both respond
       to skimmer harvesting (`action[:, 0:1]`) and diversion flushing (`action[:, 2:3]`).
     - ConvLSTM additive cell-state memory corridor (h_fast, c_mem) prevents forgetting B_sub across
       multi-day storms and cloud decks.
  3. Stateless single-step `OnnxHABStepWrapper` for Jetson Orin NX FP32/INT8 ONNX profiling.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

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


class CloudWindGatedEncoder(nn.Module):
    """Assimilates static context + cloud-masked FAI/WST with Cloud+Wind dual-gated FiLM."""

    def __init__(
        self,
        static_ch: int = 5,
        latent_ch: int = 64,
        hidden_ch: int = 96,
        met_dim: int = 7,
        use_dual_gate: bool = True,
    ) -> None:
        super().__init__()
        self.latent_ch = latent_ch
        self.half_latent = latent_ch // 2
        self.use_dual_gate = use_dual_gate

        self.static_32 = ConvBlock(static_ch, 32, stride=2)
        self.static_16 = ConvBlock(32, 64, stride=2)
        self.obs_enc = nn.Sequential(
            ConvBlock(2, 32, stride=2),
            ConvBlock(32, 48, stride=2),
        )
        # Cloud-visibility FiLM modulation on observation features
        self.film_net = nn.Conv2d(1, 96, kernel_size=3, padding=1)
        # Learned SAR-wind mixing attenuation gate (predicts optical blindness probability in [0, 1])
        self.mix_gate_mlp = nn.Sequential(
            nn.Linear(met_dim, 24),
            nn.SiLU(inplace=True),
            nn.Linear(24, 1),
        )
        # Separate posterior heads: surface sees obs directly; subsurface gated when use_dual_gate=True
        self.post_surf = nn.Sequential(
            ConvBlock(hidden_ch + 64 + 48, 96),
            ConvBlock(96, 64),
        )
        self.surf_stats = nn.Conv2d(64, self.half_latent * 2, kernel_size=1)

        self.post_sub = nn.Sequential(
            ConvBlock(hidden_ch + 64 + 48, 96),
            ConvBlock(96, 64),
        )
        self.sub_stats = nn.Conv2d(64, self.half_latent * 2, kernel_size=1)

    def encode_static(self, static_ctx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        s32 = self.static_32(static_ctx)
        s16 = self.static_16(s32)
        return s32, s16

    def compute_obs_gates(
        self,
        cloud_mask: torch.Tensor,
        met_vec: torch.Tensor,
        target_hw: Tuple[int, int],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (cloud_vis_16, surf_vis_16, sub_vis_16) each shaped (B, 1, H16, W16)."""
        cloud_vis = 1.0 - F.interpolate(cloud_mask, size=target_hw, mode="nearest")
        if self.use_dual_gate:
            mix_prob = torch.sigmoid(self.mix_gate_mlp(met_vec)).view(-1, 1, 1, 1)
            surf_vis = cloud_vis
            # During strong wind mixing, optical FAI sees zero bloom even over clear water -> attenuate sub update
            sub_vis = cloud_vis * (1.0 - 0.85 * mix_prob)
        else:
            surf_vis = cloud_vis
            sub_vis = cloud_vis
        return cloud_vis, surf_vis, sub_vis

    def encode_obs(
        self,
        h_prev: torch.Tensor,
        s16: torch.Tensor,
        obs_fai: torch.Tensor,
        obs_wst: torch.Tensor,
        cloud_mask: torch.Tensor,
        met_vec: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hw = h_prev.shape[-2:]
        obs_in = torch.cat([obs_fai, obs_wst], dim=1)
        o_feat = self.obs_enc(obs_in)
        cloud_vis, surf_vis, sub_vis = self.compute_obs_gates(cloud_mask, met_vec, hw)

        gamma, beta = torch.chunk(self.film_net(cloud_vis), 2, dim=1)
        o_surf = (o_feat * (1.0 + torch.tanh(gamma)) + beta) * surf_vis
        o_sub = (o_feat * (1.0 + torch.tanh(gamma)) + beta) * sub_vis

        f_surf = self.post_surf(torch.cat([h_prev, s16, o_surf], dim=1))
        mu_s, lv_s = torch.chunk(self.surf_stats(f_surf), 2, dim=1)

        f_sub = self.post_sub(torch.cat([h_prev, s16, o_sub], dim=1))
        mu_b, lv_b = torch.chunk(self.sub_stats(f_sub), 2, dim=1)

        mu = torch.cat([mu_s, mu_b], dim=1)
        logvar = torch.clamp(torch.cat([lv_s, lv_b], dim=1), min=-6.0, max=-1.0)
        return mu, logvar, surf_vis, sub_vis

    def forward(
        self,
        h_prev: torch.Tensor,
        static_ctx: torch.Tensor,
        obs_fai: torch.Tensor,
        obs_wst: torch.Tensor,
        cloud_mask: torch.Tensor,
        met_vec: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s32, s16 = self.encode_static(static_ctx)
        mu, logvar, surf_vis, sub_vis = self.encode_obs(h_prev, s16, obs_fai, obs_wst, cloud_mask, met_vec)
        return mu, logvar, s16, s32, surf_vis, sub_vis


class VerticalBuoyancyAdvectionTransition(nn.Module):
    """Action-conditioned two-layer buoyancy exchange + two-speed differentiable advection."""

    def __init__(self, latent_ch: int = 64, hidden_ch: int = 96, action_ch: int = 3, met_dim: int = 7) -> None:
        super().__init__()
        self.latent_ch = latent_ch
        self.half_latent = latent_ch // 2
        self.hidden_ch = hidden_ch
        self.mem_ch = hidden_ch // 2
        self.met_dim = met_dim

        self.action_down = nn.Sequential(
            ConvBlock(action_ch, 16, stride=2),
            ConvBlock(16, 16, stride=2),
        )
        self.met_mlp = nn.Sequential(
            nn.Linear(met_dim, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, 32),
        )

        # Learned vertical exchange between z_surf and z_sub driven by wind mixing & warming/stratification
        self.exchange_head = nn.Sequential(
            ConvBlock(64 + 32, 32),
            nn.Conv2d(32, 2 * self.half_latent, kernel_size=1),
        )

        # Differentiable two-speed advection velocity heads (surface faster, subsurface lagged)
        self.vel_surf_head = nn.Sequential(ConvBlock(64 + 32 + 16, 32), nn.Conv2d(32, 2, kernel_size=1))
        self.vel_sub_head = nn.Sequential(ConvBlock(64 + 32 + 16, 32), nn.Conv2d(32, 2, kernel_size=1))
        self.boom_gate_conv = nn.Conv2d(1, 1, kernel_size=1)
        self.skim_gate_conv = nn.Conv2d(1, 1, kernel_size=1)

        xs = torch.linspace(-1.0, 1.0, 16)
        ys = torch.linspace(-1.0, 1.0, 16)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("_grid_16", torch.stack([gx, gy], dim=-1).unsqueeze(0), persistent=False)

        self.surf_drive = ConvBlock(self.half_latent + 64 + 16, 48)
        self.sub_drive = ConvBlock(self.half_latent + 64 + 16, 48)
        self.lstm_gates = nn.Conv2d(self.mem_ch + 96, 4 * self.mem_ch, kernel_size=3, padding=1)
        self.prior_stats = nn.Conv2d(hidden_ch, latent_ch * 2, kernel_size=1)

    def _base_grid(self, hh: int, ww: int, ref: torch.Tensor) -> torch.Tensor:
        if hh == 16 and ww == 16:
            return self._grid_16.to(device=ref.device, dtype=ref.dtype)
        xs = torch.linspace(-1.0, 1.0, ww, device=ref.device, dtype=ref.dtype)
        ys = torch.linspace(-1.0, 1.0, hh, device=ref.device, dtype=ref.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack([gx, gy], dim=-1).unsqueeze(0)

    def forward(
        self,
        h_prev: torch.Tensor,
        z_prev: torch.Tensor,
        static_feat: torch.Tensor,
        action_eff: torch.Tensor,  # (B, 3, 64, 64): [skimmer, boom, diversion]
        met_vec: torch.Tensor,     # (B, 7)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, _, hh, ww = h_prev.shape
        a_feat = self.action_down(action_eff)
        skim_16 = F.avg_pool2d(action_eff[:, 0:1], kernel_size=4, stride=4)
        boom_16 = F.max_pool2d(action_eff[:, 1:2], kernel_size=4, stride=4)

        m_emb = self.met_mlp(met_vec).view(b, 32, 1, 1).expand(-1, -1, hh, ww)
        z_surf, z_sub = torch.chunk(z_prev, 2, dim=1)

        # 1. Two-layer vertical exchange (downward wind mixing vs. upward calm buoyancy)
        ex_logits = self.exchange_head(torch.cat([static_feat, m_emb], dim=1))
        down_logit, up_logit = torch.chunk(ex_logits, 2, dim=1)
        r_down = 0.5 * torch.sigmoid(down_logit)
        r_up = 0.5 * torch.sigmoid(up_logit)
        flux_down = r_down * z_surf
        flux_up = r_up * z_sub
        z_surf_ex = z_surf - flux_down + flux_up
        z_sub_ex = z_sub + flux_down - flux_up

        # 2. Differentiable two-speed horizontal advection (boom blocks surface flow)
        boom_att = torch.sigmoid(self.boom_gate_conv(boom_16)) * boom_16
        vel_in = torch.cat([static_feat, m_emb, a_feat], dim=1)
        v_surf = 0.24 * torch.tanh(self.vel_surf_head(vel_in)) * (1.0 - 0.85 * boom_att)
        v_sub = 0.09 * torch.tanh(self.vel_sub_head(vel_in))

        grid = self._base_grid(hh, ww, z_prev)
        grid_surf = (grid - v_surf.permute(0, 2, 3, 1)).to(dtype=z_surf_ex.dtype)
        grid_sub = (grid - v_sub.permute(0, 2, 3, 1)).to(dtype=z_sub_ex.dtype)
        z_surf_adv = F.grid_sample(
            z_surf_ex, grid_surf, mode="bilinear", padding_mode="border", align_corners=True
        )
        z_sub_adv = F.grid_sample(
            z_sub_ex, grid_sub, mode="bilinear", padding_mode="border", align_corners=True
        )

        # 3. Skimmer harvesting sink attenuates surface & shallow subsurface compartments
        skim_sink = torch.sigmoid(self.skim_gate_conv(skim_16)) * skim_16
        z_surf_eff = (0.45 * z_surf_ex + 0.55 * z_surf_adv) * (1.0 - 0.70 * skim_sink)
        z_sub_eff = (0.55 * z_sub_ex + 0.45 * z_sub_adv) * (1.0 - 0.40 * skim_sink)

        d_surf = self.surf_drive(torch.cat([z_surf_eff, static_feat, a_feat], dim=1))
        d_sub = self.sub_drive(torch.cat([z_sub_eff, static_feat, a_feat], dim=1))
        drive = torch.cat([d_surf, d_sub], dim=1)

        # 4. ConvLSTM additive cell-state memory corridor
        h_fast, c_mem = torch.chunk(h_prev, 2, dim=1)
        i_g, f_g, o_g, g_g = torch.chunk(self.lstm_gates(torch.cat([h_fast, drive], dim=1)), 4, dim=1)
        c_next = torch.sigmoid(f_g + 1.0) * c_mem + torch.sigmoid(i_g) * torch.tanh(g_g)
        h_fast_next = torch.sigmoid(o_g) * torch.tanh(c_next)
        h_next = torch.cat([h_fast_next, c_next], dim=1)

        mu_prior, logvar_prior = torch.chunk(self.prior_stats(h_next), 2, dim=1)
        logvar_prior = torch.clamp(logvar_prior, min=-6.0, max=-1.0)
        return h_next, mu_prior, logvar_prior


class SparsePointToFieldAssimilator(nn.Module):
    """Cross-scale Bayesian point-to-field updater for sparse buoy & USV observations."""

    def __init__(self, static_ch: int = 5, latent_ch: int = 64) -> None:
        super().__init__()
        self.direct_blend = nn.Parameter(torch.tensor(0.85))
        self.probe_enc = nn.Sequential(
            ConvBlock(3, 24, stride=2),
            ConvBlock(24, 32, stride=2),
        )
        # Multi-dilation spatial propagation spreads sparse point observations across the basin
        self.prop = nn.Sequential(
            ConvBlock(32 + 64, 48, dilation=1),
            ConvBlock(48, 48, dilation=2),
            ConvBlock(48, 48, dilation=4),
        )
        self.delta_mu_head = nn.Conv2d(48 + latent_ch, latent_ch, kernel_size=1)
        self.var_shrink_head = nn.Conv2d(48 + latent_ch, latent_ch, kernel_size=1)
        self.gate_head = nn.Conv2d(48 + 1, latent_ch, kernel_size=1)

    @staticmethod
    def _diffuse_water(x: torch.Tensor, water_64: torch.Tensor) -> torch.Tensor:
        y = x * water_64
        for _ in range(3):
            y = F.avg_pool2d(y, kernel_size=5, stride=1, padding=2) * water_64
        return y

    def compute_spatial_correction(
        self,
        probe_vals: torch.Tensor,
        probe_mask: torch.Tensor,
        water_64: torch.Tensor,
        prior_pred_64: Optional[torch.Tensor] = None,
        prior_std_64: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        has_probe = (probe_mask.sum(dim=(1, 2, 3), keepdim=True) > 0.5).to(dtype=probe_vals.dtype)
        if prior_pred_64 is not None and prior_std_64 is not None:
            innov = torch.abs(probe_vals - prior_pred_64) / (prior_std_64 + 0.12)
            # Robust Cauchy trust gate attenuates extreme (>2.2 sigma) single-sensor biofouling spikes
            trust_64 = 1.0 / (1.0 + (F.relu(innov - 2.2) / 1.5) ** 2)
            biofouling_score = (innov * probe_mask).amax(dim=(1, 2, 3)) * has_probe.view(-1)
            eff_mask = probe_mask * trust_64 * water_64
        else:
            biofouling_score = torch.zeros(probe_vals.shape[0], device=probe_vals.device, dtype=probe_vals.dtype)
            eff_mask = probe_mask * water_64

        prior_ref = prior_pred_64 if prior_pred_64 is not None else torch.full_like(probe_vals, 0.15)
        innov_64 = (probe_vals - prior_ref) * eff_mask
        w_diff = self._diffuse_water(eff_mask, water_64)
        innov_diff = self._diffuse_water(innov_64, water_64)
        support_64 = torch.clamp(w_diff / 0.018, 0.0, 1.0) * water_64 * has_probe
        innov_field_64 = (innov_diff / (w_diff + 1e-6)) * support_64
        corr_64 = torch.sigmoid(self.direct_blend) * innov_field_64 * water_64
        return corr_64, innov_field_64, support_64, biofouling_score

    def forward(
        self,
        mu: torch.Tensor,          # (B, 64, 16, 16)
        logvar: torch.Tensor,      # (B, 64, 16, 16)
        static_ctx: torch.Tensor,  # (B, 5, 64, 64)
        s16: torch.Tensor,         # (B, 64, 16, 16)
        probe_vals: torch.Tensor,  # (B, 1, 64, 64)
        probe_mask: torch.Tensor,  # (B, 1, 64, 64) binary {0, 1}
        prior_pred_64: Optional[torch.Tensor] = None,
        prior_std_64: Optional[torch.Tensor] = None,
        return_corr: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        water_64 = static_ctx[:, 0:1]
        water_16 = F.avg_pool2d(water_64, kernel_size=4, stride=4)
        corr_64, innov_field_64, support_64, biofouling_score = self.compute_spatial_correction(
            probe_vals, probe_mask, water_64, prior_pred_64, prior_std_64
        )

        p_in = torch.cat([innov_field_64, support_64, water_64], dim=1)
        p_feat = self.probe_enc(p_in)
        prop_feat = self.prop(torch.cat([p_feat, s16], dim=1)) * water_16

        support_16 = F.max_pool2d(support_64, kernel_size=4, stride=4)
        p_gain = torch.sigmoid(self.gate_head(torch.cat([prop_feat, support_16], dim=1))) * support_16
        delta_mu = self.delta_mu_head(torch.cat([prop_feat, mu], dim=1))
        var_shrink = F.softplus(self.var_shrink_head(torch.cat([prop_feat, mu], dim=1)))

        mu_upd = mu + p_gain * delta_mu
        lv_upd = torch.clamp(logvar - p_gain * var_shrink, min=-6.0, max=-1.0)
        if return_corr:
            return mu_upd, lv_upd, biofouling_score, corr_64
        return mu_upd, lv_upd, biofouling_score


def select_top_k_probes(
    score_map: torch.Tensor,   # (B, 1, H, W) or (H, W)
    water_mask: torch.Tensor,  # (B, 1, H, W) or (H, W)
    k: int,
    min_sep_cells: int = 6,
) -> Tuple[torch.Tensor, list]:
    """Greedy NMS selection of up to K distinct water-cell probe locations per batch item."""
    if score_map.dim() == 2:
        score_map = score_map.unsqueeze(0).unsqueeze(0)
        water_mask = water_mask.unsqueeze(0).unsqueeze(0)
    b, _, h, w = score_map.shape
    mask_out = torch.zeros_like(score_map)
    coords_batch = []
    for bi in range(b):
        sc = score_map[bi, 0].detach().clone()
        wm = water_mask[bi, 0] > 0.5
        sc = torch.where(wm, sc, torch.full_like(sc, -1e9))
        chosen = []
        for _ in range(max(0, int(k))):
            flat_idx = int(torch.argmax(sc).item())
            if float(sc.view(-1)[flat_idx].item()) < -1e8:
                break
            r = flat_idx // w
            c = flat_idx % w
            chosen.append((r, c))
            mask_out[bi, 0, r, c] = 1.0
            r0, r1 = max(0, r - min_sep_cells), min(h, r + min_sep_cells + 1)
            c0, c1 = max(0, c - min_sep_cells), min(w, c + min_sep_cells + 1)
            sc[r0:r1, c0:c1] = -1e9
        coords_batch.append(chosen)
    return mask_out, coords_batch


class TwoLayerHydroProbeHead(nn.Module):
    """Decodes latent (h, z_surf, z_sub) + static/obs skips to 64x64 surface & subsurface fields."""

    def __init__(self, latent_ch: int = 64, hidden_ch: int = 96, static_ch: int = 5) -> None:
        super().__init__()
        self.up32 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(latent_ch + hidden_ch, 64),
        )
        self.obs_mem_32 = ConvBlock(2, 16)
        self.fuse32 = nn.Sequential(ConvBlock(64 + 32 + 16, 64), ConvBlock(64, 64))
        self.up64 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(64, 32),
        )
        self.static_skip = ConvBlock(static_ch, 16)
        self.obs_mem_64 = ConvBlock(2, 12)
        self.refine = nn.Sequential(ConvBlock(32 + 16 + 12, 32), ConvBlock(32, 32))
        self.hydro_head = nn.Conv2d(32, 3, kernel_size=1)  # [surf_logit, surf_conc_logit, sub_conc_logit]
        self.fai_head = nn.Sequential(
            ConvBlock(latent_ch // 2, 24),
            nn.Conv2d(24, 1, kernel_size=1),
        )

    def forward(
        self,
        h: torch.Tensor,
        z: torch.Tensor,
        static_ctx: torch.Tensor,
        s32: torch.Tensor,
        obs_fai: Optional[torch.Tensor] = None,
        cloud_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, _, h_full, w_full = static_ctx.shape
        if obs_fai is None or cloud_mask is None:
            f_64 = torch.zeros(b, 1, h_full, w_full, device=h.device, dtype=h.dtype)
            v_64 = torch.zeros(b, 1, h_full, w_full, device=h.device, dtype=h.dtype)
        else:
            v_64 = 1.0 - cloud_mask
            f_64 = obs_fai * v_64
        dyn_64 = torch.cat([f_64, v_64], dim=1)
        dyn_32 = F.avg_pool2d(dyn_64, kernel_size=2, stride=2)

        feat = self.up32(torch.cat([h, z], dim=1))
        feat = self.fuse32(torch.cat([feat, s32, self.obs_mem_32(dyn_32)], dim=1))
        feat = self.up64(feat)
        feat = self.refine(torch.cat([feat, self.static_skip(static_ctx), self.obs_mem_64(dyn_64)], dim=1))
        logits = self.hydro_head(feat)
        surf_logit = logits[:, 0:1]
        surf_conc_logit = logits[:, 1:2]
        sub_conc_logit = logits[:, 2:3]

        z_surf = z[:, : z.shape[1] // 2]
        fai_pred_16 = torch.sigmoid(self.fai_head(z_surf))
        return surf_logit, surf_conc_logit, sub_conc_logit, fai_pred_16


class SatHABJEPAWorldModel(nn.Module):
    """Complete <10M Satellite Cyanobacterial Bloom Two-Layer JEPA/RSSM World Model."""

    def __init__(
        self,
        static_ch: int = 5,
        latent_ch: int = 64,
        hidden_ch: int = 96,
        met_dim: int = 7,
        use_dual_gate: bool = True,
    ) -> None:
        super().__init__()
        self.latent_ch = latent_ch
        self.hidden_ch = hidden_ch
        self.met_dim = met_dim
        self.use_dual_gate = use_dual_gate

        self.encoder = CloudWindGatedEncoder(
            static_ch=static_ch,
            latent_ch=latent_ch,
            hidden_ch=hidden_ch,
            met_dim=met_dim,
            use_dual_gate=use_dual_gate,
        )
        self.transition = VerticalBuoyancyAdvectionTransition(
            latent_ch=latent_ch,
            hidden_ch=hidden_ch,
            action_ch=3,
            met_dim=met_dim,
        )
        self.kalman_gate = nn.Conv2d(2 + hidden_ch, latent_ch, kernel_size=3, padding=1)
        self.point_assimilator = SparsePointToFieldAssimilator(static_ch=static_ch, latent_ch=latent_ch)
        self.probe = TwoLayerHydroProbeHead(latent_ch=latent_ch, hidden_ch=hidden_ch, static_ch=static_ch)
        self.mem_advect_scale = nn.Parameter(torch.tensor(0.05))
        self.mem_decay_logit = nn.Parameter(torch.tensor(1.4))

    def step_obs_memory(
        self,
        mem_fai: Optional[torch.Tensor],
        mem_vis: Optional[torch.Tensor],
        obs_fai: torch.Tensor,
        cloud_mask: torch.Tensor,
        static_ctx: torch.Tensor,
        met_vec: torch.Tensor,
        is_first: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Causal 64x64 wind-advected optical memory preserving sharp bloom edges across cloud/blind gaps."""
        water_mask = static_ctx[:, 0:1]
        cur_vis = (1.0 - cloud_mask) * water_mask
        if is_first or mem_fai is None or mem_vis is None:
            return obs_fai * cur_vis, cur_vis

        b, _, hh, ww = obs_fai.shape
        xs = torch.linspace(-1.0, 1.0, ww, device=mem_fai.device, dtype=mem_fai.dtype)
        ys = torch.linspace(-1.0, 1.0, hh, device=mem_fai.device, dtype=mem_fai.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        base_g = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(b, -1, -1, -1)

        scale = torch.clamp(self.mem_advect_scale, 0.0, 0.12)
        dx = (scale * torch.clamp(met_vec[:, 1], -1.5, 1.5)).view(b, 1, 1, 1)
        dy = (-scale * torch.clamp(met_vec[:, 2], -1.5, 1.5)).view(b, 1, 1, 1)
        adv_grid = torch.cat([base_g[..., 0:1] - dx, base_g[..., 1:2] - dy], dim=-1).to(dtype=mem_fai.dtype)

        mem_fai_adv = F.grid_sample(mem_fai, adv_grid, mode="bilinear", padding_mode="border", align_corners=True) * water_mask
        mem_vis_adv = F.grid_sample(mem_vis, adv_grid, mode="bilinear", padding_mode="border", align_corners=True) * water_mask

        if self.use_dual_gate:
            mix_prob = torch.sigmoid(self.encoder.mix_gate_mlp(met_vec)).view(b, 1, 1, 1).to(dtype=mem_fai.dtype)
        else:
            mix_prob = 0.0
        decay = torch.sigmoid(self.mem_decay_logit).to(dtype=mem_fai.dtype) * (1.0 - 0.55 * mix_prob)
        mem_vis_dec = mem_vis_adv * decay

        new_fai = cur_vis * obs_fai + (1.0 - cur_vis) * mem_fai_adv
        new_vis = torch.clamp(cur_vis + (1.0 - cur_vis) * mem_vis_dec, 0.0, 1.0)
        return new_fai, new_vis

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
        """Analytical visibility-masked KL divergence D_KL(q_post || p_prior) as surprise S_t."""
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
        std_16 = torch.exp(0.5 * logvar).mean(dim=1, keepdim=True)
        return F.interpolate(std_16, size=size, mode="bilinear", align_corners=False)

    def init_hidden(self, batch_size: int, device: torch.device, spatial_size: int = 16) -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_ch, spatial_size, spatial_size, device=device)

    def _dual_kalman_gain(self, h: torch.Tensor, surf_vis: torch.Tensor, sub_vis: torch.Tensor) -> torch.Tensor:
        raw_g = torch.sigmoid(self.kalman_gate(torch.cat([surf_vis, sub_vis, h], dim=1)))
        g_surf, g_sub = torch.chunk(raw_g, 2, dim=1)
        return torch.cat([g_surf * surf_vis, g_sub * sub_vis], dim=1)

    def assimilate_sparse_probes(
        self,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        static_ctx: torch.Tensor,
        s16: torch.Tensor,
        probe_vals: torch.Tensor,
        probe_mask: torch.Tensor,
        prior_pred_64: Optional[torch.Tensor] = None,
        prior_std_64: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.point_assimilator(
            mu, logvar, static_ctx, s16, probe_vals, probe_mask, prior_pred_64=prior_pred_64, prior_std_64=prior_std_64
        )

    @torch.no_grad()
    def compute_decision_aware_voi_map(
        self,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        static_ctx: torch.Tensor,
        intake_value: torch.Tensor,  # (B, H, W) or (B, 1, H, W)
        met_vec: torch.Tensor,       # (B, 7)
        h: torch.Tensor,
        s32: torch.Tensor,
        crisis_thresh: float = 0.22,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Decision-Aware VoI map = Epistemic Std * Upstream Intake Corridor * Decision Ambiguity."""
        b, _, hh, ww = static_ctx.shape
        water_mask = static_ctx[:, 0:1]
        epistemic_std = self.compute_uncertainty_map(logvar, size=(hh, ww))

        _, sc_log, bc_log, _ = self.probe(h, mu, static_ctx, s32, obs_fai=None, cloud_mask=None)
        p_surf = torch.sigmoid(sc_log)
        p_sub = torch.sigmoid(bc_log)
        p_tot = torch.clamp(0.55 * p_surf + 0.65 * p_sub, 0.0, 1.0)
        # Decision-boundary ambiguity peaks where total bloom is near intake crisis threshold
        p_crisis = torch.sigmoid(10.0 * (p_tot - crisis_thresh))
        ambiguity = 4.0 * p_crisis * (1.0 - p_crisis)

        iv = intake_value.unsqueeze(1) if intake_value.dim() == 3 else intake_value
        iv_norm = iv / (iv.amax(dim=(-2, -1), keepdim=True) + 1e-8)

        # Upstream wind-advected corridor sensitivity (sample intake footprint shifted downwind -> upstream sensitivity)
        u_norm = torch.clamp(met_vec[:, 1], -1.0, 1.0)
        v_norm = torch.clamp(met_vec[:, 2], -1.0, 1.0)
        xs = torch.linspace(-1.0, 1.0, ww, device=mu.device, dtype=mu.dtype)
        ys = torch.linspace(-1.0, 1.0, hh, device=mu.device, dtype=mu.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        base_g = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(b, -1, -1, -1)
        # Grid row + is south (-v_north), col + is east (+u_east); upstream is +wind in grid_sample source coords
        shift_x = (0.35 * u_norm).view(b, 1, 1, 1)
        shift_y = (-0.35 * v_norm).view(b, 1, 1, 1)
        upstream_g = torch.cat([base_g[..., 0:1] + shift_x, base_g[..., 1:2] + shift_y], dim=-1).to(dtype=iv_norm.dtype)
        iv_up = F.grid_sample(iv_norm, upstream_g, mode="bilinear", padding_mode="zeros", align_corners=True)
        corridor = F.avg_pool2d(torch.clamp(iv_norm + 0.85 * iv_up, 0.0, 1.5), kernel_size=7, stride=1, padding=3)

        voi_map = epistemic_std * (0.20 + 0.80 * corridor) * (0.25 + 0.75 * ambiguity) * water_mask
        return voi_map, epistemic_std * water_mask

    @torch.no_grad()
    def compute_counterfactual_evsi(
        self,
        h: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        static_ctx: torch.Tensor,
        intake_value: torch.Tensor,
        candidate_actions: Dict[str, Tuple[torch.Tensor, float]],
        met_seq: torch.Tensor,
        top_m: int = 6,
        n_samples: int = 6,
        avail_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[List[Dict[str, Any]], str, float]:
        """True Expected Value of Sample Information (EVSI): evaluates whether probing (r,c) flips optimal action."""
        s32, s16 = self.encoder.encode_static(static_ctx)
        voi_map, std_map = self.compute_decision_aware_voi_map(
            mu, logvar, static_ctx, intake_value, met_seq[:, 0], h, s32
        )
        crn_noise = torch.randn(
            n_samples, met_seq.shape[1], self.latent_ch, h.shape[-2], h.shape[-1], device=h.device, dtype=h.dtype
        )
        crn_wind = torch.randn(n_samples, met_seq.shape[1], 1, device=h.device, dtype=h.dtype) * 0.08
        base_pols = self.evaluate_counterfactual_policy(
            h, mu, static_ctx, intake_value, candidate_actions, met_seq,
            n_samples=n_samples, shared_noise=crn_noise, shared_wind_noise=crn_wind,
        )
        best_base = min(base_pols.items(), key=lambda kv: kv[1]["score"])
        best_base_name, r0 = best_base[0], best_base[1]["score"]

        cand_region = avail_mask if avail_mask is not None else static_ctx[:, 0:1]
        _, coords_batch = select_top_k_probes(voi_map, cand_region, k=top_m, min_sep_cells=6)
        coords = coords_batch[0] if coords_batch else []

        _, sc_log, bc_log, _ = self.probe(h, mu, static_ctx, s32, obs_fai=None, cloud_mask=None)
        prior_col = torch.clamp(0.55 * torch.sigmoid(sc_log) + 0.65 * torch.sigmoid(bc_log), 0.0, 1.0)
        p_std_64 = torch.clamp(std_map, 0.05, 0.40)

        ranked: List[Dict[str, Any]] = []
        for r, c in coords:
            pm = torch.zeros_like(prior_col)
            pm[0, 0, r, c] = 1.0
            y_hi = torch.clamp(prior_col + 2.0 * p_std_64, 0.0, 1.0) * pm
            y_lo = torch.clamp(prior_col - 2.0 * p_std_64, 0.0, 1.0) * pm

            mu_hi, _, _, corr_hi = self.point_assimilator(
                mu, logvar, static_ctx, s16, y_hi, pm, prior_col, p_std_64, return_corr=True
            )
            mu_lo, _, _, corr_lo = self.point_assimilator(
                mu, logvar, static_ctx, s16, y_lo, pm, prior_col, p_std_64, return_corr=True
            )

            pol_hi = self.evaluate_counterfactual_policy(
                h, mu_hi, static_ctx, intake_value, candidate_actions, met_seq,
                n_samples=n_samples, shared_noise=crn_noise, shared_wind_noise=crn_wind, init_corr_64=corr_hi,
            )
            pol_lo = self.evaluate_counterfactual_policy(
                h, mu_lo, static_ctx, intake_value, candidate_actions, met_seq,
                n_samples=n_samples, shared_noise=crn_noise, shared_wind_noise=crn_wind, init_corr_64=corr_lo,
            )
            best_hi_name, r_hi = min(pol_hi.items(), key=lambda kv: kv[1]["score"])[0], min(v["score"] for v in pol_hi.values())
            best_lo_name, r_lo = min(pol_lo.items(), key=lambda kv: kv[1]["score"])[0], min(v["score"] for v in pol_lo.values())
            evsi = max(0.0, float(r0 - 0.5 * (r_hi + r_lo)))
            ranked.append(
                {
                    "rc": (int(r), int(c)),
                    "evsi": round(evsi, 3),
                    "flips_decision": bool(best_hi_name != best_lo_name or best_hi_name != best_base_name or best_lo_name != best_base_name),
                    "best_hi": best_hi_name,
                    "best_lo": best_lo_name,
                }
            )
        ranked.sort(key=lambda d: (d["evsi"], d["flips_decision"]), reverse=True)
        return ranked, best_base_name, float(r0)

    def forward_sequence(
        self,
        static_ctx: torch.Tensor,   # (B, 5, 64, 64)
        obs_fai_seq: torch.Tensor,  # (B, T, 1, 64, 64)
        obs_wst_seq: torch.Tensor,  # (B, T, 1, 64, 64)
        cloud_seq: torch.Tensor,    # (B, T, 1, 64, 64)
        action_seq: torch.Tensor,   # (B, T, 3, 64, 64)
        met_seq: torch.Tensor,      # (B, T, 7)
        deterministic: bool = False,
        overshoot_steps: int = 2,
        probe_vals_seq: Optional[torch.Tensor] = None,
        probe_mask_seq: Optional[torch.Tensor] = None,
        probe_is_surface_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        b, t_len = obs_fai_seq.shape[:2]
        h = self.init_hidden(b, static_ctx.device, spatial_size=static_ctx.shape[-1] // 4)
        s32, s16 = self.encoder.encode_static(static_ctx)

        mu_posts, lv_posts, mu_priors, lv_priors = [], [], [], []
        surf_logits, surf_conc_logits, sub_conc_logits, fai_preds = [], [], [], []
        surprises, surf_vis_list, sub_vis_list = [], [], []
        h0_state = h
        z0_state: Optional[torch.Tensor] = None
        prev_mu_p: Optional[torch.Tensor] = None
        prev_lv_p: Optional[torch.Tensor] = None
        mem_fai: Optional[torch.Tensor] = None
        mem_vis: Optional[torch.Tensor] = None

        for t in range(t_len):
            mem_fai, mem_vis = self.step_obs_memory(
                mem_fai, mem_vis, obs_fai_seq[:, t], cloud_seq[:, t], static_ctx, met_seq[:, t], is_first=(t == 0)
            )
            mu_q, lv_q, surf_vis, sub_vis = self.encoder.encode_obs(
                h, s16, obs_fai_seq[:, t], obs_wst_seq[:, t], cloud_seq[:, t], met_seq[:, t]
            )
            z_post = self.reparameterize(mu_q, lv_q, deterministic=deterministic)

            if t == 0 or prev_mu_p is None or prev_lv_p is None:
                z_sat = z_post
                lv_sat = lv_q
                mu_p_cur = torch.zeros_like(mu_q)
                lv_p_cur = torch.zeros_like(lv_q)
                surp = torch.zeros(b, device=static_ctx.device, dtype=mu_q.dtype)
                z0_state = z_sat
            else:
                k_gain = self._dual_kalman_gain(h, surf_vis, sub_vis)
                z_sat = k_gain * z_post + (1.0 - k_gain) * prev_mu_p
                lv_sat = k_gain * lv_q + (1.0 - k_gain) * prev_lv_p
                mu_p_cur = prev_mu_p
                lv_p_cur = prev_lv_p
                surp = self.compute_surprise(mu_q, lv_q, mu_p_cur, lv_p_cur, obs_vis=surf_vis)

            # Single unified sparse point-to-field Bayesian probe update (consistent between train & test)
            if probe_vals_seq is not None and probe_mask_seq is not None:
                if bool((probe_mask_seq[:, t] > 0.5).any()):
                    with torch.no_grad():
                        _, sc_prior, bc_prior, _ = self.probe(h, z_sat, static_ctx, s32, obs_fai=None, cloud_mask=None)
                        if probe_is_surface_only:
                            prior_col = torch.sigmoid(sc_prior)
                        else:
                            prior_col = torch.clamp(0.55 * torch.sigmoid(sc_prior) + 0.65 * torch.sigmoid(bc_prior), 0.0, 1.0)
                        prior_std = torch.clamp(self.compute_uncertainty_map(lv_sat, size=static_ctx.shape[-2:]), 0.05, 0.40)
                else:
                    prior_col, prior_std = None, None
                z_t, lv_q, _, corr_64 = self.point_assimilator(
                    z_sat, lv_sat, static_ctx, s16, probe_vals_seq[:, t], probe_mask_seq[:, t],
                    prior_pred_64=prior_col, prior_std_64=prior_std, return_corr=True,
                )
            else:
                z_t = z_sat
                lv_q = lv_sat
                corr_64 = None
            if t == 0:
                z0_state = z_t

            # Causal RSSM alignment: decode step t from (h_t, z_t), then transition t -> t+1
            s_log, sc_log, bc_log, f_pred = self.probe(
                h, z_t, static_ctx, s32, mem_fai, 1.0 - mem_vis
            )
            if corr_64 is not None:
                p_post = torch.clamp(torch.sigmoid(sc_log.float()) + corr_64.float(), 1e-4, 1.0 - 1e-4)
                sc_log = torch.logit(p_post).to(dtype=sc_log.dtype)
            h_next, mu_p_next, lv_p_next = self.transition(h, z_t, s16, action_seq[:, t], met_seq[:, t])
            prev_mu_p, prev_lv_p = mu_p_next, lv_p_next
            h = h_next

            mu_posts.append(mu_q)
            lv_posts.append(lv_q)
            mu_priors.append(mu_p_cur)
            lv_priors.append(lv_p_cur)
            surf_logits.append(s_log)
            surf_conc_logits.append(sc_log)
            sub_conc_logits.append(bc_log)
            fai_preds.append(f_pred)
            surprises.append(surp)
            surf_vis_list.append(surf_vis)
            sub_vis_list.append(sub_vis)

        out: Dict[str, torch.Tensor] = {
            "mu_post": torch.stack(mu_posts, dim=1),
            "logvar_post": torch.stack(lv_posts, dim=1),
            "mu_prior": torch.stack(mu_priors, dim=1),
            "logvar_prior": torch.stack(lv_priors, dim=1),
            "surf_logits": torch.stack(surf_logits, dim=1),
            "surf_conc_logits": torch.stack(surf_conc_logits, dim=1),
            "sub_conc_logits": torch.stack(sub_conc_logits, dim=1),
            "fai_preds": torch.stack(fai_preds, dim=1),
            "surprises": torch.stack(surprises, dim=1),
            "obs_vis": torch.stack(surf_vis_list, dim=1),
            "sub_vis": torch.stack(sub_vis_list, dim=1),
        }

        k_roll = min(overshoot_steps, t_len - 1)
        if self.training and k_roll >= 1 and z0_state is not None:
            h_ov, z_ov = h0_state, z0_state.detach()
            ov_preds = []
            for k in range(k_roll):
                h_ov, mu_ov, _ = self.transition(h_ov, z_ov, s16, action_seq[:, k], met_seq[:, k])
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
        met_seq: torch.Tensor,
        deterministic: bool = True,
        noise_seq: Optional[torch.Tensor] = None,
        init_corr_64: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Pure latent counterfactual rollout for on-board skimmer/boom/diversion MPC."""
        s32, s16 = self.encoder.encode_static(static_ctx)
        h, z = h_init, z_init
        wm = static_ctx[:, 0:1]
        corr_cur = init_corr_64.to(device=h.device, dtype=h.dtype) if init_corr_64 is not None else None
        surf_probs, surf_concs, sub_concs = [], [], []
        for t in range(action_seq.shape[1]):
            h, mu_p, lv_p = self.transition(h, z, s16, action_seq[:, t], met_seq[:, t])
            if deterministic:
                z = mu_p
            elif noise_seq is not None:
                z = mu_p + torch.exp(0.5 * lv_p) * noise_seq[:, t]
            else:
                z = self.reparameterize(mu_p, lv_p, deterministic=False)
            s_log, sc_log, bc_log, _ = self.probe(h, z, static_ctx, s32, obs_fai=None, cloud_mask=None)
            sc_p = torch.sigmoid(sc_log)
            if corr_cur is not None:
                act_att = torch.clamp(
                    1.0 - 0.50 * action_seq[:, t, 0:1] - 0.25 * action_seq[:, t, 1:2] - 0.25 * action_seq[:, t, 2:3],
                    0.15,
                    1.0,
                )
                corr_cur = corr_cur * 0.92 * act_att * wm
                sc_p = torch.clamp(sc_p + corr_cur, 0.0, 1.0)
            surf_probs.append(torch.sigmoid(s_log))
            surf_concs.append(sc_p)
            sub_concs.append(torch.sigmoid(bc_log))
        return {
            "surf_probs": torch.stack(surf_probs, dim=1),
            "surf_concs": torch.stack(surf_concs, dim=1),
            "sub_concs": torch.stack(sub_concs, dim=1),
        }

    @torch.no_grad()
    def evaluate_counterfactual_policy(
        self,
        h_init: torch.Tensor,
        z_init: torch.Tensor,
        static_ctx: torch.Tensor,
        intake_value: torch.Tensor,
        candidate_actions: Dict[str, Tuple[torch.Tensor, float]],  # name -> (act_seq, eco_cost_pct)
        met_seq: torch.Tensor,
        n_samples: int = 16,
        wind_speed_std: float = 0.08,
        shared_noise: Optional[torch.Tensor] = None,
        shared_wind_noise: Optional[torch.Tensor] = None,
        init_corr_64: Optional[torch.Tensor] = None,
    ) -> Dict[str, Dict[str, float]]:
        """Evaluate candidate intake defense plans using CVaR_85 tail risk & Net Intake Protection %."""
        h_rep = h_init[:1].repeat(n_samples, 1, 1, 1)
        z_rep = z_init[:1].repeat(n_samples, 1, 1, 1)
        ctx_rep = static_ctx[:1].repeat(n_samples, 1, 1, 1)
        corr_rep = init_corr_64[:1].repeat(n_samples, 1, 1, 1) if init_corr_64 is not None else None
        iv_2d = intake_value.squeeze()
        if iv_2d.dim() > 2:
            iv_2d = iv_2d[0]
        intake_norm = (iv_2d / (iv_2d.sum() + 1e-8)).view(1, 1, iv_2d.shape[-2], iv_2d.shape[-1])

        met_rep = met_seq[:1].repeat(n_samples, 1, 1)
        if wind_speed_std > 0.0 or shared_wind_noise is not None:
            old_ws = met_rep[:, :, :1].clone()
            noise = shared_wind_noise if shared_wind_noise is not None else (torch.randn_like(old_ws) * wind_speed_std)
            new_ws = torch.clamp(old_ws + noise, 0.02, 1.5)
            ws_scale = new_ws / (old_ws + 1e-6)
            met_rep[:, :, :1] = new_ws
            met_rep[:, :, 1:3] = torch.clamp(met_rep[:, :, 1:3] * ws_scale, -1.5, 1.5)

        t_hor = met_seq.shape[1]
        noise_seq = (
            shared_noise
            if shared_noise is not None
            else torch.randn(n_samples, t_hor, self.latent_ch, h_rep.shape[-2], h_rep.shape[-1], device=h_rep.device, dtype=h_rep.dtype)
        )

        results: Dict[str, Dict[str, float]] = {}
        for name, (act_seq, eco_cost_pct) in candidate_actions.items():
            act_rep = act_seq[:1].repeat(n_samples, 1, 1, 1, 1)
            roll = self.imagine_rollout(
                h_rep, z_rep, ctx_rep, act_rep, met_rep, deterministic=False, noise_seq=noise_seq, init_corr_64=corr_rep
            )
            # (n_samples, T, H, W)
            surf = roll["surf_concs"][:, :, 0]
            intake_series = (surf * intake_norm).sum(dim=(-2, -1))  # guaranteed (n_samples, T)
            peak_scum = intake_series.max(dim=1)[0]
            cum_scum = intake_series.sum(dim=1)
            losses = torch.clamp(30.0 * cum_scum + 48.0 * peak_scum, max=85.0)
            sorted_losses, _ = torch.sort(losses, descending=True)
            k_tail = max(1, int(round(0.15 * n_samples)))
            cvar85 = float(sorted_losses[:k_tail].mean().item())
            exp_loss = float(losses.mean().item())
            net_prot = float(max(0.0, 100.0 - exp_loss - eco_cost_pct))
            score = exp_loss + 0.35 * cvar85 + eco_cost_pct
            results[name] = {
                "expected_intake_loss_pct": round(exp_loss, 2),
                "cvar85_intake_loss_pct": round(cvar85, 2),
                "eco_cost_pct": round(float(eco_cost_pct), 2),
                "expected_net_protection_pct": round(net_prot, 2),
                "score": round(score, 3),
            }
        return results

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class SatHABJEPALoss(nn.Module):
    """Combined Surface BCE+Dice+SmoothL1 + Optional Subsurface Loss + DreamerV3 KL + Overshoot."""

    def __init__(
        self, kl_weight: float = 0.005, free_bits: float = 0.1, bloom_thresh: float = 0.14, pos_weight: float = 4.0
    ) -> None:
        super().__init__()
        self.kl_weight = kl_weight
        self.free_bits = free_bits
        self.bloom_thresh = bloom_thresh
        self.pos_weight = pos_weight

    @staticmethod
    def _masked_dice(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits) * mask
        tgt = targets * mask
        num = 2.0 * (probs * tgt).sum() + 1e-5
        den = probs.sum() + tgt.sum() + 1e-5
        return 1.0 - num / den

    @staticmethod
    def _kl_diag(mu_q: torch.Tensor, lv_q: torch.Tensor, mu_p: torch.Tensor, lv_p: torch.Tensor) -> torch.Tensor:
        var_q = torch.exp(lv_q)
        var_p = torch.exp(lv_p)
        return 0.5 * ((lv_p - lv_q) + (var_q + (mu_q - mu_p) ** 2) / (var_p + 1e-6) - 1.0)

    @staticmethod
    def counterfactual_monotonicity_loss(
        surf_conc_no_act: torch.Tensor,
        surf_conc_with_act: torch.Tensor,
        intake_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Penalize unphysical predictions where skimmer/boom/diversion increases intake scum."""
        violation = F.relu(surf_conc_with_act - surf_conc_no_act)
        if intake_mask is not None:
            violation = violation * intake_mask
        return violation.mean()

    def forward(
        self,
        out: Dict[str, torch.Tensor],
        surf_gt: torch.Tensor,          # (B, T, 1, 64, 64)
        sub_gt: torch.Tensor,           # (B, T, 1, 64, 64)
        cloud_mask: torch.Tensor,       # (B, T, 1, 64, 64)
        water_mask: torch.Tensor,       # (B, 1, 64, 64)
        has_sub_gt: Optional[torch.Tensor] = None,  # (B,) 1=physics sim with B_sub GT, 0=real sat
        met_seq: Optional[torch.Tensor] = None,     # (B, T, 7) enables cross-regime mass conservation
        blind_mask: Optional[torch.Tensor] = None,  # (B, T, 1, 64, 64) artificially blinded forecast pixels
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=surf_gt.device.type, enabled=False):
            surf_gt = surf_gt.float()
            sub_gt = sub_gt.float()
            cloud_mask = cloud_mask.float()
            water_mask = water_mask.float()
            if met_seq is not None:
                met_seq = met_seq.float()
            surf_logits = out["surf_logits"].float()
            surf_conc_logits = out["surf_conc_logits"].float()
            sub_conc_logits = out["sub_conc_logits"].float()
            fai_preds = out["fai_preds"].float()
            mu_post_all = out["mu_post"].float()
            lv_post_all = out["logvar_post"].float()
            mu_prior_all = out["mu_prior"].float()
            lv_prior_all = out["logvar_prior"].float()
            obs_vis = out["obs_vis"].float()

            wm = water_mask.unsqueeze(1).expand_as(surf_gt)
            clear_m = (1.0 - cloud_mask) * wm
            if blind_mask is not None:
                bm_f = blind_mask.float()
                w_pix = clear_m * (1.0 + 4.0 * bm_f)
            else:
                bm_f = None
                w_pix = clear_m
            w_den = w_pix.sum() + 1e-6

            surf_bin = (surf_gt > self.bloom_thresh).float()
            pw = torch.tensor(self.pos_weight, device=surf_gt.device, dtype=torch.float32)
            bce_map = F.binary_cross_entropy_with_logits(surf_logits, surf_bin, pos_weight=pw, reduction="none")
            bce_surf = (bce_map * w_pix).sum() / w_den
            dice_surf = self._masked_dice(surf_logits, surf_bin, clear_m)
            if bm_f is not None:
                blind_clear = clear_m * bm_f
                if bool((blind_clear.sum() > 10.0)):
                    dice_surf = dice_surf + 0.5 * self._masked_dice(surf_logits, surf_bin, blind_clear)

            surf_pred = torch.sigmoid(surf_conc_logits)
            l1_surf = (F.smooth_l1_loss(surf_pred, torch.clamp(surf_gt, 0.0, 1.0), reduction="none") * w_pix).sum() / w_den

            sub_pred = torch.sigmoid(sub_conc_logits)
            # Optional subsurface supervision (active ONLY when true B_sub exists, i.e., physics sim)
            if has_sub_gt is not None and bool(has_sub_gt.any()):
                sub_w = has_sub_gt.float().view(-1, 1, 1, 1, 1) * wm
                sub_loss = (
                    F.smooth_l1_loss(sub_pred, torch.clamp(sub_gt, 0.0, 1.0), reduction="none") * sub_w
                ).sum() / (sub_w.sum() + 1e-6)
            else:
                sub_loss = torch.zeros((), device=surf_gt.device, dtype=torch.float32)

            # Cross-regime mass conservation self-supervision: wind-drop surfacing must draw from latent B_sub
            mass_cons_loss = torch.zeros((), device=surf_gt.device, dtype=torch.float32)
            if met_seq is not None and surf_pred.shape[1] > 1:
                wd_mask = (met_seq[:, 1:, 5] > 0.15).float().view(surf_pred.shape[0], surf_pred.shape[1] - 1, 1, 1, 1)
                if bool((wd_mask > 0.0).any()):
                    surf_jump = F.relu(surf_pred[:, 1:] - surf_pred[:, :-1])
                    excess_surfacing = (F.relu(surf_jump - sub_pred[:, :-1]) * wm[:, 1:]).mean(dim=(2, 3, 4), keepdim=True)
                    col_prev = (surf_pred[:, :-1] + sub_pred[:, :-1]) * wm[:, :-1]
                    col_curr = (surf_pred[:, 1:] + sub_pred[:, 1:]) * wm[:, 1:]
                    col_drift = torch.abs(col_curr.mean(dim=(2, 3, 4), keepdim=True) - col_prev.mean(dim=(2, 3, 4), keepdim=True))
                    mass_cons_loss = ((excess_surfacing + 0.5 * col_drift) * wd_mask).sum() / (wd_mask.sum() + 1e-6)

            # Coarse 16x16 FAI self-supervised consistency (masked average excludes cloud-edge zeros)
            cm_flat = clear_m.flatten(0, 1)
            sg_flat = torch.clamp(surf_gt, 0.0, 1.0).flatten(0, 1)
            fai_gt_16 = (F.avg_pool2d(sg_flat * cm_flat, 4, 4) / (F.avg_pool2d(cm_flat, 4, 4) + 1e-6)).view_as(fai_preds)
            vis_16 = obs_vis
            fai_mse = (((fai_preds - fai_gt_16) ** 2) * vis_16).sum() / (vis_16.sum() + 1e-6)

            # DreamerV3-style KL balancing over t >= 1
            if mu_post_all.shape[1] > 1:
                mu_q, lv_q = mu_post_all[:, 1:], lv_post_all[:, 1:]
                mu_p, lv_p = mu_prior_all[:, 1:], lv_prior_all[:, 1:]
                kl_dyn = self._kl_diag(mu_q.detach(), lv_q.detach(), mu_p, lv_p)
                kl_rep = self._kl_diag(mu_q, lv_q, mu_p.detach(), lv_p.detach())
                kl_bal = 0.8 * kl_dyn + 0.2 * kl_rep
                vis_k = obs_vis[:, 1:]
                kl_frame = (kl_bal * vis_k).sum(dim=(2, 3, 4)) / (vis_k.sum(dim=(2, 3, 4)) * kl_bal.shape[2] + 1e-6)
                kl_loss = torch.clamp(kl_frame, min=self.free_bits).mean()
            else:
                kl_loss = torch.zeros((), device=surf_gt.device, dtype=torch.float32)

            ov_loss = torch.zeros((), device=surf_gt.device, dtype=torch.float32)
            if "overshoot_pred" in out:
                ov_vis = out["overshoot_vis"].float()
                ov_err = F.smooth_l1_loss(out["overshoot_pred"].float(), out["overshoot_target"].float(), reduction="none")
                ov_loss = (ov_err * ov_vis).sum() / (ov_vis.sum() * ov_err.shape[2] + 1e-6)

            total = (
                (bce_surf + 0.7 * dice_surf)
                + 1.5 * l1_surf
                + 1.2 * sub_loss
                + 0.25 * fai_mse
                + 0.25 * mass_cons_loss
                + self.kl_weight * kl_loss
                + 0.15 * ov_loss
            )
            return total, {
                "loss_total": float(total.item()),
                "loss_surf_seg": float((bce_surf + 0.7 * dice_surf).item()),
                "loss_surf_l1": float(l1_surf.item()),
                "loss_sub": float(sub_loss.item()),
                "loss_mass_cons": float(mass_cons_loss.item()),
                "loss_kl": float(kl_loss.item()),
                "loss_overshoot": float(ov_loss.item()),
            }


class OnnxHABStepWrapper(nn.Module):
    """Stateless single-step ONNX export wrapper for Jetson Orin NX / ORT INT8 profiling."""

    def __init__(self, wm: SatHABJEPAWorldModel) -> None:
        super().__init__()
        self.wm = wm

    def forward(
        self,
        h_prev: torch.Tensor,
        mu_prior_prev: torch.Tensor,
        logvar_prior_prev: torch.Tensor,
        static_ctx: torch.Tensor,
        obs_fai: torch.Tensor,
        obs_wst: torch.Tensor,
        cloud_mask: torch.Tensor,
        action_eff: torch.Tensor,
        met_vec: torch.Tensor,
        has_prior: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu_q, lv_q, s16, s32, surf_vis, sub_vis = self.wm.encoder(
            h_prev, static_ctx, obs_fai, obs_wst, cloud_mask, met_vec
        )
        k_gain = self.wm._dual_kalman_gain(h_prev, surf_vis, sub_vis)
        hp = has_prior.view(1, 1, 1, 1)
        k_eff = hp * k_gain + (1.0 - hp)
        z_t = k_eff * mu_q + (1.0 - k_eff) * mu_prior_prev

        s_log, sc_log, bc_log, _ = self.wm.probe(h_prev, z_t, static_ctx, s32, obs_fai, cloud_mask)
        surprise = self.wm.compute_surprise(mu_q, lv_q, mu_prior_prev, logvar_prior_prev, obs_vis=surf_vis) * has_prior.view(1)
        h_next, mu_p_next, lv_p_next = self.wm.transition(h_prev, z_t, s16, action_eff, met_vec)
        return (
            h_next,
            mu_p_next,
            lv_p_next,
            torch.sigmoid(s_log),
            torch.sigmoid(sc_log),
            torch.sigmoid(bc_log),
            surprise,
        )
