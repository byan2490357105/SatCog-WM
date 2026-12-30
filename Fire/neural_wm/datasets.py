"""Datasets & Real-World Evaluators: SatFire-SimCF, WildfireSpreadTS, and USFS NIFC RDS-2025-0011."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset

# Allow importing Phase 0 satfire_edge simulator when running from Fire/ or Fire/neural_wm/.
_FIRE_ROOT = Path(__file__).resolve().parent.parent
if str(_FIRE_ROOT) not in sys.path:
    sys.path.insert(0, str(_FIRE_ROOT))

from satfire_edge.california_sim import (  # noqa: E402
    CaliforniaLandscape,
    CaliforniaWildfireEnv,
    FirebreakAction,
    santa_ana_wind_schedule,
)
from satfire_edge.satellite_sensor import SatelliteDegradationOperator  # noqa: E402


class SatFireSimCFDataset(Dataset):
    """Generates or loads counterfactual California wildfire episodes with satellite degradation."""

    def __init__(
        self,
        num_episodes: int = 200,
        seq_len: int = 12,
        seed: int = 42,
        cache_path: Optional[str] = None,
    ) -> None:
        self.num_episodes = num_episodes
        self.seq_len = seq_len
        self.seed = seed
        self.landscape = CaliforniaLandscape(size=64)
        self.static_ctx = np.stack(
            [
                self.landscape.fuel,
                self.landscape.elevation,
                self.landscape.slope_r,
                self.landscape.slope_c,
                self.landscape.wui_value * 100.0,
            ],
            axis=0,
        ).astype(np.float32)

        if cache_path and os.path.exists(cache_path):
            data = np.load(cache_path)
            self.episodes = {k: data[k] for k in data.files}
        else:
            self.episodes = self._generate_episodes()
            if cache_path:
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                np.savez_compressed(cache_path, **self.episodes)

    def _generate_episodes(self) -> Dict[str, np.ndarray]:
        rng = np.random.default_rng(self.seed)
        n = self.num_episodes
        t_len = self.seq_len

        goes_all = np.zeros((n, t_len, 1, 8, 8), dtype=np.float32)
        smoke_all = np.zeros((n, t_len, 1, 8, 8), dtype=np.float32)
        action_all = np.zeros((n, t_len, 2, 64, 64), dtype=np.float32)
        wind_all = np.zeros((n, t_len, 3), dtype=np.float32)
        active_all = np.zeros((n, t_len, 1, 64, 64), dtype=np.float32)
        burned_all = np.zeros((n, t_len, 1, 64, 64), dtype=np.float32)

        for i in range(n):
            env = CaliforniaWildfireEnv(self.landscape, seed=self.seed + i)
            sensor = SatelliteDegradationOperator(fine_size=64, seed=self.seed + 1000 + i)

            # Random counterfactual firebreak intervention (50% no-action / 50% randomized line).
            if rng.random() > 0.25:
                r0 = int(rng.integers(18, 42))
                c0 = int(rng.integers(6, 30))
                r1 = int(np.clip(r0 + rng.integers(8, 22), 0, 63))
                c1 = int(np.clip(c0 + rng.integers(10, 26), 0, 63))
                width = int(rng.choice([1, 2, 3]))
                issued = int(rng.integers(0, 4))
                lead = int(rng.choice([1, 2]))
                env.add_action(FirebreakAction("RandFB", [(r0, c0), (r1, c1)], width, issued, lead))

            for t in range(t_len):
                mph, wr, wc = santa_ana_wind_schedule(t)
                obs = sensor.observe(env.active_fire, env.intensity, (wr, wc), step=t)
                goes_all[i, t, 0] = obs.goes_thermal_coarse
                smoke_all[i, t, 0] = obs.smoke_mask_coarse.astype(np.float32)
                action_all[i, t, 0] = env.constructed_mask.astype(np.float32)
                action_all[i, t, 1] = env.constructed_mask.astype(np.float32) * 0.5
                wind_all[i, t] = np.array([mph / 100.0, wr, wc], dtype=np.float32)
                active_all[i, t, 0] = env.active_fire.astype(np.float32)
                burned_all[i, t, 0] = env.burned.astype(np.float32)
                env.step()

        return {
            "goes": goes_all,
            "smoke": smoke_all,
            "action": action_all,
            "wind": wind_all,
            "active": active_all,
            "burned": burned_all,
        }

    def __len__(self) -> int:
        return self.num_episodes

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "static_ctx": torch.from_numpy(self.static_ctx),
            "goes_seq": torch.from_numpy(self.episodes["goes"][idx]),
            "smoke_seq": torch.from_numpy(self.episodes["smoke"][idx]),
            "action_seq": torch.from_numpy(self.episodes["action"][idx]),
            "wind_seq": torch.from_numpy(self.episodes["wind"][idx]),
            "active_gt": torch.from_numpy(self.episodes["active"][idx]),
            "burned_gt": torch.from_numpy(self.episodes["burned"][idx]),
        }


class WildfireSpreadTSDataset(Dataset):
    """Real-world satellite adapter for WildfireSpreadTS (NeurIPS 2023, 23-ch GeoTIFF or HDF5/NPZ)."""

    # Official 23-channel indices verified on WildfireSpreadTS GeoTIFFs
    CH_M11 = 0
    CH_NDVI = 3
    CH_PRECIP = 5
    CH_WIND_SPD = 6
    CH_WIND_DIR = 7
    CH_TMAX = 9
    CH_ERC = 10
    CH_HUMIDITY = 11
    CH_SLOPE = 12
    CH_ASPECT = 13
    CH_ELEV = 14
    CH_LC_TYPE1 = 16
    CH_FCST_WIND_SPD = 18
    CH_FCST_WIND_DIR = 19
    CH_FCST_TEMP = 20
    CH_FCST_HUMIDITY = 21
    CH_ACTIVE_FIRE = 22

    def __init__(
        self,
        data_dir: str,
        years: Optional[List[str]] = None,
        seq_len: int = 5,
        patch_size: int = 64,
        smoke_occlusion_rate: float = 0.25,
        max_samples: int = 0,
        stride: int = 2,
        seed: int = 42,
        preload_ram: bool = False,
        preload_workers: int = 4,
    ) -> None:
        self.data_dir = Path(data_dir)
        # Auto-descend if caller passed parent kaggle dataset root
        if (self.data_dir / "WildfireSpreadTS").is_dir():
            self.data_dir = self.data_dir / "WildfireSpreadTS"

        self.years = [str(y) for y in years] if years else None
        self.seq_len = seq_len
        self.patch_size = patch_size
        self.smoke_occlusion_rate = float(smoke_occlusion_rate)
        self.seed = seed

        # Mode A: legacy .h5/.npz files
        self.legacy_files = sorted(list(self.data_dir.glob("*.h5")) + list(self.data_dir.glob("*.npz")))
        self.windows: List[List[Path]] = []

        if not self.legacy_files:
            # Mode B: official <YEAR>/<fire_id>/<YYYY-MM-DD>.tif tree
            year_dirs = (
                [self.data_dir / y for y in self.years if (self.data_dir / y).is_dir()]
                if self.years
                else sorted([p for p in self.data_dir.iterdir() if p.is_dir() and p.name.isdigit()])
            )
            if not year_dirs:
                # Also handle pointing directly at a year directory
                year_dirs = [self.data_dir]

            for ydir in year_dirs:
                fire_dirs = sorted([d for d in ydir.iterdir() if d.is_dir()])
                for fdir in fire_dirs:
                    tifs = sorted(fdir.glob("*.tif"))
                    if len(tifs) < self.seq_len:
                        continue
                    for s_idx in range(0, len(tifs) - self.seq_len + 1, max(1, stride)):
                        self.windows.append(tifs[s_idx : s_idx + self.seq_len])

            if not self.windows:
                raise FileNotFoundError(
                    f"No WildfireSpreadTS .tif fire sequences (len>={self.seq_len}) or .h5/.npz found in {self.data_dir}."
                )

            rng = np.random.default_rng(self.seed)
            order = rng.permutation(len(self.windows))
            self.windows = [self.windows[i] for i in order]
            if max_samples > 0 and len(self.windows) > max_samples:
                self.windows = self.windows[:max_samples]

        self._cache: Optional[List[Dict[str, torch.Tensor]]] = None
        if preload_ram and self.windows:
            total = len(self.windows)
            self._cache = [None] * total  # type: ignore[list-item]
            with ThreadPoolExecutor(max_workers=max(1, preload_workers)) as ex:
                for done_idx, (i, item) in enumerate(
                    ex.map(lambda pair: (pair[0], self._load_tif_window(pair[1], pair[0])), enumerate(self.windows)),
                    start=1,
                ):
                    self._cache[i] = item
                    if done_idx % 100 == 0 or done_idx == total:
                        print(f"  Preloaded {done_idx}/{total} WildfireSpreadTS sequences into RAM")

    def __len__(self) -> int:
        return len(self.legacy_files) if self.legacy_files else len(self.windows)

    def _crop_or_pad(self, arr: np.ndarray, cr: int, cc: int) -> np.ndarray:
        """Crop (T, C, H, W) around (cr, cc) to (T, C, P, P) with zero-padding at borders."""
        t, c, h, w = arr.shape
        p = self.patch_size
        half = p // 2
        r0, r1 = cr - half, cr - half + p
        c0, c1 = cc - half, cc - half + p

        out = np.zeros((t, c, p, p), dtype=np.float32)
        sr0, sr1 = max(0, r0), min(h, r1)
        sc0, sc1 = max(0, c0), min(w, c1)
        dr0, dr1 = sr0 - r0, sr1 - r0
        dc0, dc1 = sc0 - c0, sc1 - c0
        if sr1 > sr0 and sc1 > sc0:
            out[:, :, dr0:dr1, dc0:dc1] = arr[:, :, sr0:sr1, sc0:sc1]
        return out

    def _load_tif_window(self, paths: List[Path], idx: int) -> Dict[str, torch.Tensor]:
        import rasterio

        frames = []
        for p in paths:
            with rasterio.open(p) as src:
                frames.append(src.read().astype(np.float32))
        arr = np.stack(frames, axis=0)  # (T, 23, H, W)

        _, _, h, w = arr.shape
        # Locate active fire centroid (prefer day 0, else first day with active fire)
        cr, cc = h // 2, w // 2
        for t in range(arr.shape[0]):
            pts = np.argwhere(np.nan_to_num(arr[t, self.CH_ACTIVE_FIRE], nan=0.0) > 0.0)
            if len(pts) > 0:
                cr = int(np.median(pts[:, 0]))
                cc = int(np.median(pts[:, 1]))
                break

        crop = self._crop_or_pad(arr, cr, cc)  # (T, 23, 64, 64)
        t_use = crop.shape[0]

        # Build 5-channel geophysical static context (64x64)
        ndvi = np.clip(np.nan_to_num(crop[0, self.CH_NDVI], nan=0.0) / 10000.0, -0.2, 1.0)
        elev = np.clip(np.nan_to_num(crop[0, self.CH_ELEV], nan=0.0) / 3000.0, 0.0, 1.5)
        slope_rad = np.deg2rad(np.nan_to_num(crop[0, self.CH_SLOPE], nan=0.0))
        aspect_rad = np.deg2rad(np.nan_to_num(crop[0, self.CH_ASPECT], nan=0.0))
        slope_r = np.clip(np.tan(slope_rad) * np.cos(aspect_rad), -1.0, 1.0)
        slope_c = np.clip(np.tan(slope_rad) * np.sin(aspect_rad), -1.0, 1.0)
        erc = np.clip(np.nan_to_num(crop[0, self.CH_ERC], nan=0.0) / 100.0, 0.0, 1.5)
        static_ctx = np.stack([ndvi, elev, slope_r, slope_c, erc], axis=0).astype(np.float32)

        active_gt = (np.nan_to_num(crop[:, self.CH_ACTIVE_FIRE], nan=0.0) > 0.0).astype(np.float32)[:, None, :, :]
        burned_gt = np.maximum.accumulate(active_gt, axis=0)

        # Synthesize 8x8 coarse GOES thermal obs + real/controlled smoke occlusion
        goes_clear = active_gt.reshape(t_use, 1, 8, 8, 8, 8).mean(axis=(3, 5))
        nan_mask = np.isnan(crop[:, self.CH_M11]) | np.isnan(crop[:, self.CH_NDVI])
        smoke_seq = (nan_mask.reshape(t_use, 1, 8, 8, 8, 8).mean(axis=(3, 5)) > 0.45).astype(np.float32)

        if self.smoke_occlusion_rate > 0.0:
            rng = np.random.default_rng(self.seed * 997 + idx)
            for t in range(t_use):
                if rng.random() < self.smoke_occlusion_rate:
                    r0 = int(rng.integers(0, 5))
                    c0 = int(rng.integers(0, 5))
                    smoke_seq[t, 0, r0 : r0 + 4, c0 : c0 + 4] = 1.0

        goes_seq = (goes_clear * (1.0 - smoke_seq)).astype(np.float32)

        # Daily fire-weather vector (7-dim): [wind_spd, cos(dir), sin(dir), tmax_norm, humid_norm, precip_norm, daily_erc]
        wind_seq = np.zeros((t_use, 7), dtype=np.float32)
        for t in range(t_use):
            spd_map = crop[t, self.CH_WIND_SPD]
            dir_map = crop[t, self.CH_WIND_DIR]
            if np.isnan(spd_map).all():
                spd_map = crop[t, self.CH_FCST_WIND_SPD]
                dir_map = crop[t, self.CH_FCST_WIND_DIR]
            spd = float(np.nanmean(spd_map)) if not np.isnan(spd_map).all() else 4.0
            wdir = float(np.nanmean(dir_map)) if not np.isnan(dir_map).all() else 225.0
            rad = np.deg2rad(wdir)

            t_map = crop[t, self.CH_TMAX] if not np.isnan(crop[t, self.CH_TMAX]).all() else crop[t, self.CH_FCST_TEMP]
            t_raw = float(np.nanmean(t_map)) if not np.isnan(t_map).all() else 301.15
            t_c = (t_raw - 273.15) if t_raw > 150.0 else t_raw
            tmax_norm = float(np.clip(t_c / 45.0, -0.5, 1.5))

            h_map = crop[t, self.CH_HUMIDITY] if not np.isnan(crop[t, self.CH_HUMIDITY]).all() else crop[t, self.CH_FCST_HUMIDITY]
            h_raw = float(np.nanmean(h_map)) if not np.isnan(h_map).all() else 0.006
            humid_norm = float(np.clip(h_raw * 100.0, 0.0, 2.5))

            p_map = crop[t, self.CH_PRECIP]
            p_raw = float(np.nanmean(p_map)) if not np.isnan(p_map).all() else 0.0
            precip_norm = float(np.clip(p_raw / 20.0, 0.0, 2.0))

            e_map = crop[t, self.CH_ERC]
            e_raw = float(np.nanmean(e_map)) if not np.isnan(e_map).all() else 60.0
            erc_norm = float(np.clip(e_raw / 100.0, 0.0, 1.5))

            wind_seq[t] = [
                float(np.clip(spd / 20.0, 0.0, 1.5)),
                float(np.cos(rad)),
                float(np.sin(rad)),
                tmax_norm,
                humid_norm,
                precip_norm,
                erc_norm,
            ]

        action_seq = np.zeros((t_use, 2, self.patch_size, self.patch_size), dtype=np.float32)

        lc_arr = np.nan_to_num(crop[0, self.CH_LC_TYPE1], nan=0.0)
        lc_pos = lc_arr[lc_arr > 0]
        lc_dom = int(np.median(lc_pos)) if len(lc_pos) > 0 else 10
        if 1 <= lc_dom <= 5:
            biome_id = 0  # Forest
        elif 6 <= lc_dom <= 9:
            biome_id = 1  # Shrubland / Savanna
        else:
            biome_id = 2  # Grassland / Other

        return {
            "static_ctx": torch.from_numpy(static_ctx),
            "goes_seq": torch.from_numpy(goes_seq),
            "smoke_seq": torch.from_numpy(smoke_seq),
            "action_seq": torch.from_numpy(action_seq),
            "wind_seq": torch.from_numpy(wind_seq),
            "active_gt": torch.from_numpy(active_gt),
            "burned_gt": torch.from_numpy(burned_gt),
            "biome_id": torch.tensor(biome_id, dtype=torch.long),
        }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self._cache is not None:
            return self._cache[idx]
        if self.windows:
            return self._load_tif_window(self.windows[idx], idx)

        path = self.legacy_files[idx]
        if path.suffix == ".npz":
            arr = np.load(path)["data"]
        else:
            import h5py

            with h5py.File(path, "r") as f:
                key = list(f.keys())[0]
                arr = f[key][:]

        t_avail, _, h, w = arr.shape
        t_use = min(self.seq_len, t_avail)
        ch0 = max(0, (h - self.patch_size) // 2)
        cw0 = max(0, (w - self.patch_size) // 2)
        crop = arr[:t_use, :, ch0 : ch0 + self.patch_size, cw0 : cw0 + self.patch_size].astype(np.float32)

        static_ctx = np.nan_to_num(crop[0, :5], nan=0.0)
        active_gt = (np.nan_to_num(crop[:, -1:], nan=0.0) > 0).astype(np.float32)
        burned_gt = np.maximum.accumulate(active_gt, axis=0)
        goes_seq = active_gt.reshape(t_use, 1, 8, 8, 8, 8).mean(axis=(3, 5))
        smoke_seq = np.zeros_like(goes_seq)
        action_seq = np.zeros((t_use, 2, self.patch_size, self.patch_size), dtype=np.float32)
        wind_seq = np.zeros((t_use, 7), dtype=np.float32)
        wind_seq[:, 0] = 0.45
        wind_seq[:, 2] = 1.0
        wind_seq[:, 3] = 0.65
        wind_seq[:, 4] = 0.60
        wind_seq[:, 6] = 0.60

        return {
            "static_ctx": torch.from_numpy(static_ctx),
            "goes_seq": torch.from_numpy(goes_seq),
            "smoke_seq": torch.from_numpy(smoke_seq),
            "action_seq": torch.from_numpy(action_seq),
            "wind_seq": torch.from_numpy(wind_seq),
            "active_gt": torch.from_numpy(active_gt),
            "burned_gt": torch.from_numpy(burned_gt),
            "biome_id": torch.tensor(1, dtype=torch.long),
        }


class NIFCFirelineEvaluator:
    """Evaluator for real USFS/NIFC RDS-2025-0011 fireline outcomes ('Held' vs 'Burned Over')."""

    @staticmethod
    def evaluate_predictions(y_true_burned_over: np.ndarray, y_prob_breach: np.ndarray) -> Dict[str, float]:
        from sklearn.metrics import f1_score, roc_auc_score

        auroc = float(roc_auc_score(y_true_burned_over, y_prob_breach))
        f1 = float(f1_score(y_true_burned_over, (y_prob_breach >= 0.5).astype(int)))
        return {"nifc_breach_auroc": auroc, "nifc_breach_f1": f1}
