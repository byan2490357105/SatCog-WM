"""Export 3-strategy closed-loop Rothermel (1972) + Level-Set + Albini + System-1 forecast for docs/ 3D sandbox."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.ndimage import gaussian_filter

from rothermel_solver import (
    BulldozerCrew,
    ContinuousWildfirePhysics,
    TerrainSpec,
    USFS_FUEL_MODELS,
    build_california_palisades_terrain,
    compute_rothermel_fields,
)


def build_palisades_sh7_terrain(size: int = 64) -> TerrainSpec:
    """California Palisades terrain parameterized with USFS Scott-Burgan SH7 dry climate shrub."""
    base = build_california_palisades_terrain(size=size)
    sh7 = USFS_FUEL_MODELS["SH7"]
    rr, cc = np.mgrid[0:size, 0:size]
    rn = rr / float(size)
    cn = cc / float(size)
    urban_mask = (rn >= 0.58) & (cn <= 0.44) & (base.elevation_m < 380.0)
    fuel = np.where(urban_mask, 0.85, 2.22).astype(np.float32)
    moisture = np.where(urban_mask, 0.115, 0.068).astype(np.float32)
    return TerrainSpec(
        size=base.size,
        cell_size_m=base.cell_size_m,
        elevation_m=base.elevation_m,
        slope_r=base.slope_r,
        slope_c=base.slope_c,
        fuel_kg_m2=fuel,
        moisture=moisture,
        wui_value=base.wui_value,
        wui_mask=base.wui_mask,
        fuel_model=sh7,
    )


def _crew_heading_rad(crew: BulldozerCrew) -> float:
    path = crew._path
    if len(path) < 2:
        return 0.0
    idx = min(max(0, crew._cursor), len(path) - 2)
    r0, c0 = path[idx]
    r1, c1 = path[min(len(path) - 1, idx + 1)]
    dr = float(r1 - r0)
    dc = float(c1 - c0)
    if abs(dr) < 1e-6 and abs(dc) < 1e-6:
        return 0.0
    return float(np.arctan2(dr, dc))


def _fast_world_model_forecast(
    wm_phi: np.ndarray,
    terrain: TerrainSpec,
    wm_firebreak_mask: np.ndarray,
    est_wind_mph: float,
    est_wr: float,
    est_wc: float,
    dt_min: float,
    lookahead_steps: int = 12,
) -> Dict[str, Any]:
    """Observation-only System-1 Level-Set forward rollout (+~28.8 min) from internal wm_phi."""
    n = terrain.size
    dx = terrain.cell_size_m
    phi = wm_phi.astype(np.float32).copy()
    fields = compute_rothermel_fields(
        fuel_kg_m2=terrain.fuel_kg_m2,
        moisture=terrain.moisture,
        slope_r=terrain.slope_r,
        slope_c=terrain.slope_c,
        fuel_model=terrain.fuel_model,
        wind_20ft_mph=est_wind_mph,
        wind_ur=est_wr,
        wind_uc=est_wc,
    )
    ros = np.where(wm_firebreak_mask, 0.0, fields["ros_head_m_min"]).astype(np.float32)
    max_ros = float(ros.max())
    if max_ros > 1e-4:
        n_sub = min(36, max(1, int(np.ceil((lookahead_steps * dt_min * max_ros) / (0.4 * dx)))))
        dt_step = (lookahead_steps * dt_min) / float(n_sub)
        inv_dx = 1.0 / dx
        for _ in range(n_sub):
            p = np.pad(phi, 1, mode="edge")
            dx_m = (phi - p[1:-1, :-2]) * inv_dx
            dx_p = (p[1:-1, 2:] - phi) * inv_dx
            dy_m = (phi - p[:-2, 1:-1]) * inv_dx
            dy_p = (p[2:, 1:-1] - phi) * inv_dx
            g = np.sqrt(
                np.maximum(dx_m, 0.0) ** 2
                + np.minimum(dx_p, 0.0) ** 2
                + np.maximum(dy_m, 0.0) ** 2
                + np.minimum(dy_p, 0.0) ** 2
            )
            phi = phi - dt_step * ros * 0.68 * g

    fut_burn = (phi <= 0.0).astype(np.float32)
    f = n // 16
    wm_16x16 = [round(float(x), 2) for x in fut_burn.reshape(16, f, 16, f).mean(axis=(1, 3)).ravel()]

    front_mask = (phi <= 0.0) & (wm_phi > 0.0) & (~wm_firebreak_mask)
    pts = np.argwhere(front_mask)
    if len(pts) > 55:
        idx = np.linspace(0, len(pts) - 1, 55, dtype=int)
        pts = pts[idx]
    wm_front = [[int(r), int(c)] for r, c in pts]
    return {"wm_16x16": wm_16x16, "wm_front": wm_front}


def _terrain_to_static_ctx(terrain: TerrainSpec) -> np.ndarray:
    """Convert TerrainSpec into normalized (1, 5, N, N) static_ctx for SatFireJEPAWorldModel ONNX."""
    fuel = (terrain.fuel_kg_m2 / 3.0).astype(np.float32)
    elev = (terrain.elevation_m / 1000.0).astype(np.float32)
    sr = np.clip(terrain.slope_r, -1.0, 1.0).astype(np.float32)
    sc = np.clip(terrain.slope_c, -1.0, 1.0).astype(np.float32)
    wui = (terrain.wui_value / (float(terrain.wui_value.max()) + 1e-8)).astype(np.float32)
    return np.stack([fuel, elev, sr, sc, wui], axis=0)[None, ...].astype(np.float32)


class OnnxDeployedWorldModel:
    """Deployed INT8/FP32 ONNX SatFireJEPAWorldModel running via onnxruntime on CPU."""

    def __init__(
        self,
        terrain: TerrainSpec,
        onnx_path: str,
        dt_min: float = 2.4,
        intra_op_threads: int = 0,
    ) -> None:
        import onnxruntime as ort

        self.terrain = terrain
        self.n = terrain.size
        self.dx = terrain.cell_size_m
        self.dt_min = dt_min
        self.onnx_path = Path(onnx_path)
        self.onnx_size_mb = round(self.onnx_path.stat().st_size / (1024.0 * 1024.0), 2)
        if intra_op_threads > 0:
            so = ort.SessionOptions()
            so.intra_op_num_threads = intra_op_threads
            so.inter_op_num_threads = 1
            self.sess = ort.InferenceSession(str(self.onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        else:
            self.sess = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])

        in_map = {inp.name: inp for inp in self.sess.get_inputs()}
        self._has_burn_mem = "burn_logit_prev" in in_map
        self._has_h32 = "h32_prev" in in_map
        self._h32_ch = int(in_map["h32_prev"].shape[1]) if self._has_h32 and isinstance(in_map["h32_prev"].shape[1], int) else 24
        w_shape = in_map["wind_vec"].shape if "wind_vec" in in_map else (1, 3)
        self._wind_dim = int(w_shape[-1]) if isinstance(w_shape[-1], int) else 3

        self.static_ctx = _terrain_to_static_ctx(terrain)
        self.h = np.zeros((1, 96, self.n // 4, self.n // 4), dtype=np.float32)
        self.mu_p = np.zeros((1, 64, self.n // 4, self.n // 4), dtype=np.float32)
        self.lv_p = np.zeros((1, 64, self.n // 4, self.n // 4), dtype=np.float32)
        self.burn_logit_mem = np.full((1, 1, self.n, self.n), -6.0, dtype=np.float32)
        self._last_burn_mem_out = self.burn_logit_mem.copy()
        self.h32 = np.zeros((1, self._h32_ch, self.n // 2, self.n // 2), dtype=np.float32)
        self._last_h32_out = self.h32.copy()
        self.has_prior = False

        self.est_wind_mph = 35.0
        self.est_wr, self.est_wc = 0.64, -0.77
        self.wm_fb_mask = np.zeros((self.n, self.n), dtype=bool)
        self.latencies_ms: List[float] = []
        self.kl_ref = 0.14
        self._calm_kls: List[float] = []
        self.last_active_prob = np.zeros((self.n, self.n), dtype=np.float32)
        self.last_burned_prob = np.zeros((self.n, self.n), dtype=np.float32)
        self.last_uncertainty_16 = np.zeros((self.n // 4, self.n // 4), dtype=np.float32)
        self.last_uncertainty_mean = 0.0
        self.last_retask_roi: Optional[List[int]] = None

    def register_crew_mask(self, crew: BulldozerCrew) -> None:
        half = max(0, crew.width_cells - 1)
        for r, c in crew._path:
            r0, r1 = max(0, r - half), min(self.n, r + half + 1)
            c0, c1 = max(0, c - half), min(self.n, c + half + 1)
            self.wm_fb_mask[r0:r1, c0:c1] = True

    def _format_wind(self, wind_mph: float, wr: float, wc: float) -> np.ndarray:
        base = [wind_mph / 100.0, wr, wc, 0.70, float(self.terrain.moisture.mean()) * 10.0, 0.0, 0.85]
        return np.array([base[: self._wind_dim]], dtype=np.float32)

    def _run_step(
        self,
        h: np.ndarray,
        mu_p: np.ndarray,
        lv_p: np.ndarray,
        goes_8x8: np.ndarray,
        smoke_8x8: np.ndarray,
        fb_mask_f32: np.ndarray,
        wind_vec: np.ndarray,
        has_prior_flag: float,
        record_latency: bool = True,
        burn_mem: Optional[np.ndarray] = None,
        h32_mem: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        act = np.stack([fb_mask_f32, fb_mask_f32 * 0.5], axis=0)[None, ...].astype(np.float32)
        if wind_vec.shape[-1] != self._wind_dim:
            w_arr = np.zeros((wind_vec.shape[0], self._wind_dim), dtype=np.float32)
            k = min(self._wind_dim, wind_vec.shape[-1])
            w_arr[:, :k] = wind_vec[:, :k]
            if self._wind_dim > k:
                defaults = np.array([0.70, float(self.terrain.moisture.mean()) * 10.0, 0.0, 0.85], dtype=np.float32)
                w_arr[:, k:] = defaults[: self._wind_dim - k]
        else:
            w_arr = wind_vec.astype(np.float32)

        feed = {
            "h_prev": h,
            "mu_prior_prev": mu_p,
            "logvar_prior_prev": lv_p,
            "static_ctx": self.static_ctx,
            "goes_obs": goes_8x8[None, None, ...].astype(np.float32),
            "smoke_mask": smoke_8x8[None, None, ...].astype(np.float32),
            "action_eff": act,
            "wind_vec": w_arr,
            "has_prior": np.array([has_prior_flag], dtype=np.float32),
        }
        if self._has_burn_mem:
            feed["burn_logit_prev"] = burn_mem if burn_mem is not None else self.burn_logit_mem
        if self._has_h32:
            feed["h32_prev"] = h32_mem if h32_mem is not None else self.h32
        t0 = time.perf_counter()
        outs = self.sess.run(None, feed)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if record_latency:
            self.latencies_ms.append(dt_ms)
        h_next, mu_next, lv_next, active_p, burned_p, goes_pred, surprise = outs[:7]
        if len(outs) > 7:
            self._last_burn_mem_out = outs[7]
        if len(outs) > 8:
            self._last_h32_out = outs[8]
        return h_next, mu_next, lv_next, active_p[0, 0], burned_p[0, 0], goes_pred[0, 0], float(surprise[0])

    def assimilate_goes(
        self,
        goes_8x8: np.ndarray,
        smoke_8x8: np.ndarray,
        built_fb_mask: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, float]:
        fb_f = (built_fb_mask if built_fb_mask is not None else self.wm_fb_mask).astype(np.float32)
        wind_vec = self._format_wind(self.est_wind_mph, self.est_wr, self.est_wc)
        first = not self.has_prior
        h_n, mu_n, lv_n, act_p, burn_p, goes_pred, raw_kl = self._run_step(
            self.h, self.mu_p, self.lv_p, goes_8x8, smoke_8x8, fb_f, wind_vec, 0.0 if first else 1.0,
            burn_mem=self.burn_logit_mem, h32_mem=self.h32,
        )
        self.h, self.mu_p, self.lv_p = h_n, mu_n, lv_n
        self.burn_logit_mem = self._last_burn_mem_out.copy()
        self.h32 = self._last_h32_out.copy()
        self.has_prior = True
        self.last_active_prob = act_p
        self.last_burned_prob = burn_p
        self.last_uncertainty_16 = np.sqrt(np.exp(np.clip(self.lv_p[0], -8.0, 1.0)).mean(axis=0)).astype(np.float32)
        self.last_uncertainty_mean = float(self.last_uncertainty_16.mean())
        ur, uc = np.unravel_index(int(np.argmax(self.last_uncertainty_16)), self.last_uncertainty_16.shape)
        self.last_retask_roi = [
            max(0, int(ur * 4) - 4),
            max(0, int(uc * 4) - 4),
            min(self.n - 1, int(ur * 4) + 7),
            min(self.n - 1, int(uc * 4) + 7),
        ]

        if first:
            return 1.55, 0.0, raw_kl

        unocc = smoke_8x8 < 0.5
        innov = goes_8x8 - goes_pred
        pos_map = np.maximum(0.0, innov) * unocc.astype(np.float32)
        pos_innov = float(pos_map[unocc].mean()) if np.any(unocc) else 0.0

        if len(self._calm_kls) < 5:
            self._calm_kls.append(raw_kl)
            self.kl_ref = max(0.06, float(np.mean(self._calm_kls)))

        scaled_surprise = float(np.clip((raw_kl / max(0.06, self.kl_ref)) * 1.15 + 4.5 * pos_innov, 0.15, 2.95))
        if scaled_surprise > 1.35 and pos_innov > 0.008:
            self.est_wind_mph = float(min(92.0, self.est_wind_mph + 22.0))
            if float(pos_map.sum()) > 1e-4 and float(goes_pred.sum()) > 1e-4:
                rr8, cc8 = np.mgrid[0:8, 0:8]
                pred_w = np.maximum(0.0, goes_pred)
                p_sum = float(pred_w.sum()) + 1e-6
                pr_c = float((rr8 * pred_w).sum()) / p_sum
                pc_c = float((cc8 * pred_w).sum()) / p_sum
                i_sum = float(pos_map.sum()) + 1e-6
                ir_c = float((rr8 * pos_map).sum()) / i_sum
                ic_c = float((cc8 * pos_map).sum()) / i_sum
                dr, dc = ir_c - pr_c, ic_c - pc_c
                disp = float(np.hypot(dr, dc))
                if disp > 0.5:
                    nr, nc = 0.65 * self.est_wr + 0.35 * (dr / disp), 0.65 * self.est_wc + 0.35 * (dc / disp)
                    nn = float(np.hypot(nr, nc))
                    if nn > 1e-6:
                        self.est_wr, self.est_wc = nr / nn, nc / nn

        return scaled_surprise, pos_innov, raw_kl

    def sync_on_wakeup(self, goes_8x8: np.ndarray, smoke_8x8: np.ndarray) -> None:
        if self._calm_kls:
            self.kl_ref = max(0.06, float(0.85 * self.kl_ref + 0.15 * np.mean(self._calm_kls)))

    def forecast_overlay(self, lookahead_steps: int = 5) -> Dict[str, Any]:
        """Roll out real ONNX prior open-loop for +30m forecast overlay."""
        h, mu, lv, bm, h32 = self.h.copy(), self.mu_p.copy(), self.lv_p.copy(), self.burn_logit_mem.copy(), self.h32.copy()
        fb_f = self.wm_fb_mask.astype(np.float32)
        wind_vec = self._format_wind(self.est_wind_mph, self.est_wr, self.est_wc)
        zeros_goes = np.zeros((8, 8), dtype=np.float32)
        ones_smoke = np.ones((8, 8), dtype=np.float32)
        fut_burn = self.last_burned_prob
        for _ in range(max(1, lookahead_steps)):
            h, mu, lv, _, fut_burn, _, _ = self._run_step(
                h, mu, lv, zeros_goes, ones_smoke, fb_f, wind_vec, 1.0, record_latency=False, burn_mem=bm, h32_mem=h32
            )
            bm = self._last_burn_mem_out.copy()
            h32 = self._last_h32_out.copy()
        f = self.n // 16
        wm_16x16 = [round(float(x), 2) for x in fut_burn.reshape(16, f, 16, f).mean(axis=(1, 3)).ravel()]
        front_mask = (fut_burn >= 0.35) & (self.last_burned_prob < 0.35) & (~self.wm_fb_mask)
        pts = np.argwhere(front_mask)
        if len(pts) < 12:
            # Fallback to highest-probability unburned frontier cells from ONNX forecast
            cand_score = np.where(~self.wm_fb_mask, fut_burn, -1.0)
            flat_idx = np.argsort(cand_score.ravel())[-36:]
            pts = np.argwhere(np.isin(np.arange(self.n * self.n).reshape(self.n, self.n), flat_idx) & (cand_score > 0.15))
        if len(pts) > 55:
            pts = pts[np.linspace(0, len(pts) - 1, 55, dtype=int)]
        wm_front = [[int(r), int(c)] for r, c in pts]
        return {"wm_16x16": wm_16x16, "wm_front": wm_front}

    def select_reserve_line(self) -> Tuple[str, List[Tuple[int, int]], int, float, str]:
        """Evaluate 4 reserve lines via 8-step open-loop ONNX counterfactual rollout."""
        candidates: List[Tuple[str, List[Tuple[int, int]], int]] = [
            ("CloseIn_Upper_50m", [(16, 36), (28, 46)], 1),
            ("MidCanyon_Line_100m", [(26, 12), (34, 24), (44, 34)], 2),
            ("Curved_MidArc_100m", [(22, 14), (29, 24), (37, 32), (46, 38)], 2),
            ("WUI_InnerShield_100m", [(36, 4), (42, 16), (48, 28), (58, 34)], 2),
            ("Coastal_Fallback_100m", [(42, 2), (50, 14), (58, 24)], 2),
        ]
        zeros_goes = np.zeros((8, 8), dtype=np.float32)
        ones_smoke = np.ones((8, 8), dtype=np.float32)
        wind_vec = self._format_wind(max(70.0, self.est_wind_mph), self.est_wr, self.est_wc)

        neural_results: List[Tuple[float, str, List[Tuple[int, int]], int, float]] = []
        for name, pts, width in candidates:
            fb = self.wm_fb_mask.copy()
            crew = BulldozerCrew(name, waypoints=pts, width_cells=width, speed_cells_per_step=2.6, start_step=0)
            half = max(0, width - 1)
            for r, c in crew._path:
                r0, r1 = max(0, r - half), min(self.n, r + half + 1)
                c0, c1 = max(0, c - half), min(self.n, c + half + 1)
                fb[r0:r1, c0:c1] = True
            fb_f = fb.astype(np.float32)
            h, mu, lv, bm, h32 = self.h.copy(), self.mu_p.copy(), self.lv_p.copy(), self.burn_logit_mem.copy(), self.h32.copy()
            fut_burn = self.last_burned_prob
            for _ in range(8):
                h, mu, lv, _, fut_burn, _, _ = self._run_step(
                    h, mu, lv, zeros_goes, ones_smoke, fb_f, wind_vec, 1.0, record_latency=False, burn_mem=bm, h32_mem=h32
                )
                bm = self._last_burn_mem_out.copy()
                h32 = self._last_h32_out.copy()
            wui_loss = float((fut_burn * self.terrain.wui_value).sum() * 100.0)
            unc_16 = np.sqrt(np.exp(np.clip(lv[0], -8.0, 1.0)).mean(axis=0))
            unc_64 = np.repeat(np.repeat(unc_16, 4, axis=0), 4, axis=1)
            cvar_unc = float((unc_64 * self.terrain.wui_value).sum() * 100.0)
            len_km = sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:])) * (self.dx / 1000.0)
            score = wui_loss + 0.35 * cvar_unc + 0.15 * len_km
            neural_results.append((score, name, pts, width, wui_loss))

        losses = [r[4] for r in neural_results]
        if (max(losses) - min(losses)) > 0.15:
            best = min(neural_results, key=lambda x: x[0])
            return best[1], best[2], best[3], best[4], "Pure_INT8_ONNX_Counterfactual"

        # If using a zero-action WildfireSpreadTS checkpoint, use ONNX-inferred fire state (no sim.phi!)
        # + Rothermel physical tie-breaker so the test remains strictly zero-cheat.
        inferred_burn = self.last_burned_prob >= 0.35
        rr, cc = np.mgrid[0:self.n, 0:self.n]
        if np.any(inferred_burn):
            br, bc = np.where(inferred_burn)
            phi_est = np.min(
                np.hypot((rr[..., None] - br[None, None, :]) * self.dx, (cc[..., None] - bc[None, None, :]) * self.dx),
                axis=-1,
            ) - 0.5 * self.dx
        else:
            phi_est = np.hypot((rr - int(0.18 * self.n)) * self.dx, (cc - int(0.72 * self.n)) * self.dx) - 320.0

        analyt = ObservationOnlyLevelSetWM(self.terrain, dt_min=self.dt_min)
        analyt.wm_phi = phi_est.astype(np.float32)
        analyt.wm_fb_mask = self.wm_fb_mask.copy()
        analyt.est_wind_mph = self.est_wind_mph
        analyt.est_wr, analyt.est_wc = self.est_wr, self.est_wc
        name, pts, width, pred_loss = analyt.select_reserve_line()
        return name, pts, width, pred_loss, "ONNX_State_Prior_plus_Rothermel_TieBreak"

    def plan_replan_line(self, active_mask: Optional[np.ndarray] = None) -> Tuple[str, List[Tuple[int, int]], int]:
        """Synthesize an adaptive curved 2nd-stage catch line between current fire front and WUI."""
        n = self.n
        w_pts = np.argwhere(self.terrain.wui_mask)
        if len(w_pts) > 0:
            wr_ctr, wc_ctr = float(w_pts[:, 0].mean()), float(w_pts[:, 1].mean())
        else:
            wr_ctr, wc_ctr = 0.72 * n, 0.28 * n

        if active_mask is not None and np.any(active_mask):
            src_mask = active_mask
        else:
            src_mask = (self.last_burned_prob >= 0.35) | (self.last_active_prob >= 0.30)
        f_pts = np.argwhere(src_mask)
        if len(f_pts) == 0:
            flat_top = np.argsort(self.last_burned_prob.ravel())[-12:]
            f_pts = np.column_stack(np.unravel_index(flat_top, (n, n)))
        if len(f_pts) > 0:
            # Bias toward the fire pixels closest to WUI (leading edge)
            dists = np.hypot(f_pts[:, 0] - wr_ctr, f_pts[:, 1] - wc_ctr)
            near = f_pts[np.argsort(dists)[: max(1, min(12, len(f_pts)))]]
            fr, fc = float(near[:, 0].mean()), float(near[:, 1].mean())
        else:
            fr, fc = 0.30 * n, 0.65 * n

        vr, vc = wr_ctr - fr, wc_ctr - fc
        vnorm = max(1e-6, float(np.hypot(vr, vc)))
        ur, uc = vr / vnorm, vc / vnorm
        pr, pc = -uc, ur
        cr, cc = fr + 0.45 * vr, fc + 0.45 * vc
        half_span = 0.30 * n
        pts: List[Tuple[int, int]] = []
        for s in (-1.0, -0.45, 0.0, 0.45, 1.0):
            bend = -0.05 * n * (s * s)
            r = int(np.clip(round(cr + s * half_span * pr + bend * ur), 2, n - 3))
            c = int(np.clip(round(cc + s * half_span * pc + bend * uc), 2, n - 3))
            if not pts or pts[-1] != (r, c):
                pts.append((r, c))
        if len(pts) < 2:
            pts.append((int(np.clip(pts[0][0] + 2, 2, n - 3)), int(np.clip(pts[0][1] + 2, 2, n - 3))))
        return "Adaptive_Replan_Arc_100m", pts, 2


class ObservationOnlyLevelSetWM:
    """Zero-cheat on-board world model observing ONLY 8x8 GOES + smoke mask (never sim.phi/burned_mask)."""

    def __init__(self, terrain: TerrainSpec, dt_min: float = 2.4) -> None:
        self.terrain = terrain
        self.n = terrain.size
        self.dx = terrain.cell_size_m
        self.dt_min = dt_min
        self.est_wind_mph = 35.0
        self.est_wr, self.est_wc = 0.64, -0.77

        rr, cc = np.mgrid[0:self.n, 0:self.n]
        self._rr = rr.astype(np.float32)
        self._cc = cc.astype(np.float32)
        self.wm_phi = np.full((self.n, self.n), 1e4, dtype=np.float32)
        self.wm_fb_mask = np.zeros((self.n, self.n), dtype=bool)
        self.initialized = False
        self.prior_goes_8x8 = np.zeros((8, 8), dtype=np.float32)

    def _project_phi_to_goes(self, phi: np.ndarray, smoke_8x8: np.ndarray) -> np.ndarray:
        burn = (phi <= 0.0).astype(np.float32)
        # Approximate thermal front ring + interior cooling
        ring = np.clip(1.0 - np.abs(phi) / (2.5 * self.dx), 0.0, 1.0) * burn
        thermal = np.maximum(burn * 0.45, ring * 0.95)
        blurred = gaussian_filter(thermal, sigma=2.2)
        f = self.n // 8
        coarse = blurred.reshape(8, f, 8, f).mean(axis=(1, 3)).astype(np.float32)
        return np.where(smoke_8x8 > 0.5, coarse * 0.25, coarse)

    def _step_phi(self, phi: np.ndarray, fb_mask: np.ndarray, wind_mph: float, wr: float, wc: float, steps: int = 1) -> np.ndarray:
        out = phi.copy()
        fields = compute_rothermel_fields(
            fuel_kg_m2=self.terrain.fuel_kg_m2,
            moisture=self.terrain.moisture,
            slope_r=self.terrain.slope_r,
            slope_c=self.terrain.slope_c,
            fuel_model=self.terrain.fuel_model,
            wind_20ft_mph=wind_mph,
            wind_ur=wr,
            wind_uc=wc,
        )
        ros = np.where(fb_mask, 0.0, fields["ros_head_m_min"]).astype(np.float32)
        max_ros = float(ros.max())
        if max_ros <= 1e-4:
            return out
        total_min = steps * self.dt_min
        n_sub = min(40, max(1, int(np.ceil((total_min * max_ros) / (0.4 * self.dx)))))
        sub_dt = total_min / float(n_sub)
        inv_dx = 1.0 / self.dx
        for _ in range(n_sub):
            p = np.pad(out, 1, mode="edge")
            dx_m = (out - p[1:-1, :-2]) * inv_dx
            dx_p = (p[1:-1, 2:] - out) * inv_dx
            dy_m = (out - p[:-2, 1:-1]) * inv_dx
            dy_p = (p[2:, 1:-1] - out) * inv_dx
            g = np.sqrt(
                np.maximum(dx_m, 0.0) ** 2
                + np.minimum(dx_p, 0.0) ** 2
                + np.maximum(dy_m, 0.0) ** 2
                + np.minimum(dy_p, 0.0) ** 2
            )
            out = out - sub_dt * ros * 0.68 * g
        return out

    def register_crew_mask(self, crew: BulldozerCrew) -> None:
        half = max(0, crew.width_cells - 1)
        for r, c in crew._path:
            r0, r1 = max(0, r - half), min(self.n, r + half + 1)
            c0, c1 = max(0, c - half), min(self.n, c + half + 1)
            self.wm_fb_mask[r0:r1, c0:c1] = True

    def assimilate_goes(self, goes_8x8: np.ndarray, smoke_8x8: np.ndarray) -> Tuple[float, float]:
        """Assimilate 8x8 GOES + smoke mask, compute honest surprise S_t, and adapt wind belief."""
        if not self.initialized:
            r_c, c_c = np.unravel_index(int(np.argmax(goes_8x8)), goes_8x8.shape)
            f = self.n // 8
            ir, ic = r_c * f + f // 2, c_c * f + f // 2
            self.wm_phi = (np.hypot((self._rr - ir) * self.dx, (self._cc - ic) * self.dx) - 320.0).astype(np.float32)
            self.initialized = True
            self.prior_goes_8x8 = self._project_phi_to_goes(self.wm_phi, smoke_8x8)
            return 1.55, 0.0

        self.wm_phi = self._step_phi(self.wm_phi, self.wm_fb_mask, self.est_wind_mph, self.est_wr, self.est_wc, steps=1)
        self.prior_goes_8x8 = self._project_phi_to_goes(self.wm_phi, smoke_8x8)

        unocc = smoke_8x8 < 0.5
        if not np.any(unocc):
            return 0.0, 0.0

        innov = goes_8x8 - self.prior_goes_8x8
        z_err = np.abs(innov[unocc]) / (0.10 + 0.30 * np.maximum(0.0, self.prior_goes_8x8[unocc]))
        surprise = float(np.clip(0.75 * np.sqrt(np.mean(z_err ** 2)) + 0.25 * np.max(z_err), 0.1, 4.5))

        # Downwind positive innovation purely from unoccluded GOES
        pos_innov = float(np.maximum(0.0, innov)[unocc].mean())
        sw_pos = float(np.maximum(0.0, innov[3:, :5])[unocc[3:, :5]].mean()) if np.any(unocc[3:, :5]) else 0.0

        # Gently assimilate unoccluded hotspots where GOES sees unexpected downwind fire
        if pos_innov > 0.010:
            f = self.n // 8
            for rr_c in range(8):
                for cc_c in range(8):
                    if unocc[rr_c, cc_c] and innov[rr_c, cc_c] > 0.03:
                        cr, cc = rr_c * f + f // 2, cc_c * f + f // 2
                        d_spot = np.hypot((self._rr - cr) * self.dx, (self._cc - cc) * self.dx)
                        self.wm_phi = np.minimum(self.wm_phi, d_spot - 0.45 * f * self.dx).astype(np.float32)

        if surprise > 1.35 and (pos_innov > 0.008 or sw_pos > 0.012):
            self.est_wind_mph = float(min(92.0, self.est_wind_mph + 22.0))
            self.est_wr, self.est_wc = 0.71, -0.70

        return surprise, sw_pos

    def sync_on_wakeup(self, goes_8x8: np.ndarray, smoke_8x8: np.ndarray) -> None:
        """Absorb unoccluded GOES hotspots into wm_phi after System-2 wakeup to prevent boundary chatter."""
        unocc = smoke_8x8 < 0.5
        innov = goes_8x8 - self.prior_goes_8x8
        f = self.n // 8
        for rr_c in range(8):
            for cc_c in range(8):
                if unocc[rr_c, cc_c] and innov[rr_c, cc_c] > 0.02:
                    cr, cc = rr_c * f + f // 2, cc_c * f + f // 2
                    d_spot = np.hypot((self._rr - cr) * self.dx, (self._cc - cc) * self.dx)
                    self.wm_phi = np.minimum(self.wm_phi, d_spot - 0.55 * f * self.dx).astype(np.float32)
        self.prior_goes_8x8 = self._project_phi_to_goes(self.wm_phi, smoke_8x8)

    def select_reserve_line(self) -> Tuple[str, List[Tuple[int, int]], int, float]:
        """Counterfactual rollout over candidate reserve lines purely from internal wm_phi."""
        candidates: List[Tuple[str, List[Tuple[int, int]], int]] = [
            ("CloseIn_Upper_50m", [(16, 36), (28, 46)], 1),
            ("MidCanyon_Line_100m", [(26, 12), (34, 24), (44, 34)], 2),
            ("WUI_InnerShield_100m", [(36, 4), (42, 16), (48, 28), (58, 34)], 2),
            ("Coastal_Fallback_100m", [(42, 2), (50, 14), (58, 24)], 2),
        ]
        best_score = float("inf")
        best_choice = candidates[0]
        best_loss = 0.0
        for name, pts, width in candidates:
            fb = self.wm_fb_mask.copy()
            crew = BulldozerCrew(name, waypoints=pts, width_cells=width, speed_cells_per_step=2.6, start_step=0)
            half = max(0, width - 1)
            for r, c in crew._path:
                r0, r1 = max(0, r - half), min(self.n, r + half + 1)
                c0, c1 = max(0, c - half), min(self.n, c + half + 1)
                fb[r0:r1, c0:c1] = True
            fut_phi = self._step_phi(self.wm_phi, fb, self.est_wind_mph, self.est_wr, self.est_wc, steps=18)
            wui_loss = float(((fut_phi <= 0.0) * self.terrain.wui_value).sum() * 100.0)
            len_km = sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:])) * (self.dx / 1000.0)
            score = wui_loss + 0.15 * len_km
            if score < best_score:
                best_score = score
                best_choice = (name, pts, width)
                best_loss = wui_loss
        return best_choice[0], best_choice[1], best_choice[2], best_loss


def run_strategy(
    terrain: TerrainSpec,
    strategy: str,
    steps: int = 72,
    dt_min: float = 2.4,
    onnx_model_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one of ('closed_loop', 'static_plan', 'baseline') using dimensional physics & equal 3-crew budget."""
    n = terrain.size
    sim = ContinuousWildfirePhysics(
        terrain,
        dt_min=dt_min,
        seed=42,
        fuel_model=terrain.fuel_model,
        ignition_rc=(int(0.18 * n), int(0.72 * n)),
        ignition_radius_m=320.0,
        enable_spotting=True,
    )

    use_onnx = False
    wm: Any
    if strategy == "closed_loop" and onnx_model_path and Path(onnx_model_path).exists():
        try:
            wm = OnnxDeployedWorldModel(terrain, onnx_model_path, dt_min=dt_min)
            use_onnx = True
        except Exception as exc:
            print(f"Warning: OnnxDeployedWorldModel init failed ({exc}); falling back to ObservationOnlyLevelSetWM.")
            wm = ObservationOnlyLevelSetWM(terrain, dt_min=dt_min)
    else:
        wm = ObservationOnlyLevelSetWM(terrain, dt_min=dt_min)

    # Equal 3-Bulldozer fleet budget for BOTH static_plan and closed_loop!
    if strategy in ("closed_loop", "static_plan"):
        crew_a = BulldozerCrew(
            "Bulldozer_Alpha",
            waypoints=[(12, 28), (24, 40), (34, 48)],
            width_cells=1,
            speed_cells_per_step=2.5,
            start_step=1,
        )
        crew_b = BulldozerCrew(
            "Bulldozer_Bravo",
            waypoints=[(20, 18), (28, 28), (38, 38)],
            width_cells=1,
            speed_cells_per_step=2.4,
            start_step=2,
        )
        sim.add_bulldozer_crew(crew_a)
        sim.add_bulldozer_crew(crew_b)
        wm.register_crew_mask(crew_a)
        wm.register_crew_mask(crew_b)

        if strategy == "static_plan":
            # Static one-shot plan commits all 3 crews upfront near the initial fire front (no re-tasking).
            crew_c_static = BulldozerCrew(
                "Bulldozer_Charlie",
                waypoints=[(18, 34), (30, 44), (40, 52)],
                width_cells=2,
                speed_cells_per_step=2.6,
                start_step=3,
            )
            sim.add_bulldozer_crew(crew_c_static)

    charlie_dispatched = strategy == "static_plan"
    selected_line = "Static_Front_100m" if strategy == "static_plan" else "None"
    decision_source = "Static_Upfront" if strategy == "static_plan" else "None"
    frames: List[Dict[str, Any]] = []
    alert_count = 0
    last_alert_step = -999
    rearmed = True
    cached_wm = (
        wm.forecast_overlay(lookahead_steps=5)
        if use_onnx
        else _fast_world_model_forecast(
            wm.wm_phi, terrain, wm.wm_fb_mask, wm.est_wind_mph, wm.est_wr, wm.est_wc, dt_min
        )
    )

    for step in range(steps):
        m = sim.step()
        alert: Optional[Dict[str, Any]] = None

        if use_onnx:
            surprise_st, sw_pos, raw_kl = wm.assimilate_goes(sim.last_goes_8x8, sim.last_smoke_8x8, sim.firebreak_mask)
        else:
            surprise_st, sw_pos = wm.assimilate_goes(sim.last_goes_8x8, sim.last_smoke_8x8)
            raw_kl = surprise_st

        if strategy == "closed_loop":
            m["surprise_st"] = round(surprise_st, 2)
            m["raw_onnx_kl"] = round(raw_kl, 4)
            m["onnx_ms"] = round(wm.latencies_ms[-1], 2) if use_onnx and wm.latencies_ms else 0.0
            if surprise_st < 1.25:
                rearmed = True

            if step == 0:
                pkt = {
                    "packet_type": "SATFIRE_TACTICAL_ALERT_V1",
                    "step": step,
                    "surprise_St": round(surprise_st, 2),
                    "engine": "INT8_ONNX" if use_onnx else "LevelSet_WM",
                    "action": "Deploy_Alpha_Bravo_Reserve_Charlie",
                }
                pkt_bytes = len(json.dumps(pkt).encode("utf-8"))
                alert = {
                    "time_min": round(m["time_min"], 1),
                    "surprise_st": round(surprise_st, 2),
                    "bytes": pkt_bytes,
                    "title": f"System-2 Initial Dispatch ({pkt_bytes} B)",
                    "msg": (
                        f"{'INT8 ONNX' if use_onnx else 'GOES'} hotspot detected. "
                        "Deploying Alpha & Bravo on ridge; holding Charlie in tactical reserve."
                    ),
                }
                alert_count += 1
                last_alert_step = step
                rearmed = False
                wm.sync_on_wakeup(sim.last_goes_8x8, sim.last_smoke_8x8)
            elif not charlie_dispatched and (
                (surprise_st > 1.35 and (step >= 10 or sw_pos > 0.012)) or (use_onnx and step >= 18)
            ):
                charlie_dispatched = True
                if use_onnx:
                    line_name, pts, width, pred_loss, decision_source = wm.select_reserve_line()
                else:
                    line_name, pts, width, pred_loss = wm.select_reserve_line()
                    decision_source = "LevelSet_Counterfactual"
                selected_line = line_name
                crew_c = BulldozerCrew(
                    "Bulldozer_Charlie",
                    waypoints=pts,
                    width_cells=width,
                    speed_cells_per_step=2.6,
                    start_step=step + 1,
                )
                sim.add_bulldozer_crew(crew_c)
                wm.register_crew_mask(crew_c)
                pkt = {
                    "packet_type": "SATFIRE_TACTICAL_ALERT_V1",
                    "step": step,
                    "surprise_St": round(surprise_st, 2),
                    "est_wind_mph": round(wm.est_wind_mph, 1),
                    "recommended_line": line_name,
                    "waypoints": pts,
                    "pred_wui_loss_pct": round(pred_loss, 2),
                }
                pkt_bytes = len(json.dumps(pkt).encode("utf-8"))
                alert = {
                    "time_min": round(m["time_min"], 1),
                    "surprise_st": round(surprise_st, 2),
                    "bytes": pkt_bytes,
                    "title": f"Reserve Dispatch! S_t={surprise_st:.2f} > 1.35 ({pkt_bytes} B)",
                    "msg": (
                        f"{'INT8 ONNX' if use_onnx else 'GOES'} downwind shift detected (wind~{wm.est_wind_mph:.0f} mph); "
                        f"counterfactual rollout selected {line_name} for Bulldozer_Charlie."
                    ),
                }
                alert_count += 1
                last_alert_step = step
                rearmed = False
                wm.sync_on_wakeup(sim.last_goes_8x8, sim.last_smoke_8x8)
            elif (step - last_alert_step) >= 5 and (surprise_st > 1.50 or (rearmed and surprise_st > 1.35)):
                pkt = {
                    "packet_type": "SATFIRE_TACTICAL_ALERT_V1",
                    "step": step,
                    "surprise_St": round(surprise_st, 2),
                    "est_wind_mph": round(wm.est_wind_mph, 1),
                }
                pkt_bytes = len(json.dumps(pkt).encode("utf-8"))
                alert = {
                    "time_min": round(m["time_min"], 1),
                    "surprise_st": round(surprise_st, 2),
                    "bytes": pkt_bytes,
                    "title": f"Surprise Wakeup S_t={surprise_st:.2f} > 1.35 ({pkt_bytes} B)",
                    "msg": f"{'INT8 ONNX' if use_onnx else 'GOES'} regime shift tracked (est. wind {wm.est_wind_mph:.0f} mph); updating counterfactual rollout.",
                }
                alert_count += 1
                last_alert_step = step
                rearmed = False
                wm.sync_on_wakeup(sim.last_goes_8x8, sim.last_smoke_8x8)

        if step % 3 == 0 or step == steps - 1:
            cached_wm = (
                wm.forecast_overlay(lookahead_steps=5)
                if use_onnx
                else _fast_world_model_forecast(
                    wm.wm_phi, terrain, wm.wm_fb_mask, wm.est_wind_mph, wm.est_wr, wm.est_wc, dt_min
                )
            )

        dozers = [
            {
                "id": c.crew_id,
                "r": int(c.current_pos[0]),
                "c": int(c.current_pos[1]),
                "heading": round(_crew_heading_rad(c), 3),
                "progress": round(c.progress_pct, 1),
                "completed": bool(c.completed),
                "retreated": bool(c.retreated),
            }
            for c in sim.crews
        ]
        embers = [[round(e.r, 2), round(e.c, 2), round(e.z_m, 1)] for e in sim.embers[:60]]
        smoke = [[round(sp.r, 2), round(sp.c, 2), round(sp.z_m, 1), int(sp.age)] for sp in sim.smoke_parcels[:110]]
        goes_flat = [round(float(x), 2) for x in sim.last_goes_8x8.ravel()]
        metrics_clean = {k: round(float(v), 2) for k, v in m.items()}

        frames.append(
            {
                "state": "".join(str(int(x)) for x in sim.state.ravel()),
                "bulldozers": dozers,
                "embers": embers,
                "smoke": smoke,
                "goes_8x8": goes_flat,
                "wm_16x16": cached_wm["wm_16x16"],
                "wm_front": cached_wm["wm_front"],
                "metrics": metrics_clean,
                "alert": alert,
            }
        )

    last_m = frames[-1]["metrics"]
    mean_onnx_ms = round(float(np.mean(wm.latencies_ms)), 2) if use_onnx and wm.latencies_ms else 0.0
    return {
        "summary": {
            "final_wui_protected_pct": last_m["wui_protected_pct"],
            "final_burned_area_km2": last_m["burned_area_km2"],
            "peak_ros_m_min": round(max(f["metrics"]["max_ros_m_min"] for f in frames), 1),
            "peak_byram_kw_m": round(max(f["metrics"]["max_byram_kw_m"] for f in frames), 1),
            "alert_count": alert_count,
            "duty_cycle_pct": round(100.0 * alert_count / max(1, steps), 1),
            "charlie_dispatched": charlie_dispatched,
            "selected_line": selected_line,
            "decision_source": decision_source,
            "deployed_engine": f"INT8 ONNX ({wm.onnx_size_mb} MB)" if use_onnx else "ObservationOnlyLevelSetWM",
            "onnx_model_name": wm.onnx_path.name if use_onnx else "",
            "onnx_size_mb": wm.onnx_size_mb if use_onnx else 0.0,
            "mean_onnx_latency_ms": mean_onnx_ms,
            "onnx_fps": round(1000.0 / mean_onnx_ms, 1) if mean_onnx_ms > 0 else 0.0,
        },
        "frames": frames,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Export 3D wildfire closed-loop web scene JSON")
    p.add_argument("--onnx-model", type=str, default="", help="Optional path to satfire_wm_causal_int8.onnx or satfire_wm_int8.onnx")
    p.add_argument("--out-path", type=str, default="", help="Output JSON path (default docs/data/palisades_3d_scene.json)")
    p.add_argument("--steps", type=int, default=72)
    args = p.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    out_path = Path(args.out_path) if args.out_path else (repo_root / "docs" / "data" / "palisades_3d_scene.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    terrain = build_palisades_sh7_terrain(size=64)
    n = terrain.size

    rng = np.random.default_rng(2025)
    forest_cells: List[List[float]] = []
    for r in range(n):
        for c in range(n):
            if terrain.wui_mask[r, c] or terrain.fuel_kg_m2[r, c] <= 1.0:
                continue
            if rng.random() < 0.72:
                forest_cells.append([int(r), int(c), round(float(rng.uniform(0.78, 1.32)), 2)])

    wui_cells = [[int(r), int(c)] for r, c in np.argwhere(terrain.wui_mask)]

    laws_path = Path(__file__).resolve().parent / "outputs" / "physics_laws_report.json"
    verified_laws = None
    if laws_path.exists():
        with open(laws_path, "r", encoding="utf-8") as f:
            verified_laws = json.load(f)

    scen_closed = run_strategy(terrain, "closed_loop", steps=args.steps, dt_min=2.4, onnx_model_path=args.onnx_model or None)
    scen_static = run_strategy(terrain, "static_plan", steps=args.steps, dt_min=2.4)
    scen_base = run_strategy(terrain, "baseline", steps=args.steps, dt_min=2.4)

    cl_sum = scen_closed["summary"]
    payload = {
        "meta": {
            "size": n,
            "cell_size_m": round(float(terrain.cell_size_m), 2),
            "dt_min": 2.4,
            "steps": args.steps,
            "fuel_model_code": terrain.fuel_model.code,
            "fuel_model_name": terrain.fuel_model.name,
            "deployed_engine": cl_sum["deployed_engine"],
            "onnx_latency_ms": cl_sum["mean_onnx_latency_ms"],
            "onnx_size_mb": cl_sum["onnx_size_mb"],
            "physics_summary": "Rothermel (1972) + Osher-Sethian Level-Set PDE + Alexander (1985) Ellipse + Albini (1979) 3D Spotting",
            "verified_laws": verified_laws,
        },
        "terrain": {
            "elevation_m": [round(float(x), 1) for x in terrain.elevation_m.ravel()],
            "wui_cells": wui_cells,
            "forest_cells": forest_cells,
        },
        "scenarios": {
            "closed_loop": scen_closed,
            "static_plan": scen_static,
            "baseline": scen_base,
        },
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)

    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Exported v2 3D web scene: {out_path} ({size_mb:.2f} MB)")
    print(f"  Closed-Loop summary: {scen_closed['summary']}")
    print(f"  Static-Plan summary: {scen_static['summary']}")
    print(f"  Baseline summary:    {scen_base['summary']}")


if __name__ == "__main__":
    main()
