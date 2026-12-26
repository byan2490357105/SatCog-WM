"""Datasets & Real-World Evaluators: SatFire-SimCF, WildfireSpreadTS, and USFS NIFC RDS-2025-0011."""

from __future__ import annotations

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
    """Real-world satellite adapter for WildfireSpreadTS (NeurIPS 2023, 23-channel HDF5/NPZ)."""

    def __init__(self, data_dir: str, seq_len: int = 8, patch_size: int = 64) -> None:
        self.data_dir = Path(data_dir)
        self.seq_len = seq_len
        self.patch_size = patch_size
        self.files = sorted(list(self.data_dir.glob("*.h5")) + list(self.data_dir.glob("*.npz")))
        if not self.files:
            raise FileNotFoundError(
                f"No WildfireSpreadTS .h5/.npz files found in {self.data_dir}. "
                "Download from Zenodo (WildfireSpreadTS) and pass --data-dir."
            )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        path = self.files[idx]
        if path.suffix == ".npz":
            arr = np.load(path)["data"]  # Expected (T, 23, H, W)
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

        # Map standard WildfireSpreadTS channels: VIIRS active fire (ch 22), DEM/slope/NDVI.
        static_ctx = np.nan_to_num(crop[0, :5], nan=0.0)
        active_gt = (np.nan_to_num(crop[:, -1:], nan=0.0) > 0).astype(np.float32)
        burned_gt = np.maximum.accumulate(active_gt, axis=0)

        # Synthesize 8x8 GOES coarse thermal obs from real VIIRS 375m sequence.
        goes_seq = active_gt.reshape(t_use, 1, 8, 8, 8, 8).mean(axis=(3, 5))
        smoke_seq = np.zeros_like(goes_seq)
        action_seq = np.zeros((t_use, 2, self.patch_size, self.patch_size), dtype=np.float32)
        wind_seq = np.zeros((t_use, 3), dtype=np.float32)
        wind_seq[:, 0] = 0.45

        return {
            "static_ctx": torch.from_numpy(static_ctx),
            "goes_seq": torch.from_numpy(goes_seq),
            "smoke_seq": torch.from_numpy(smoke_seq),
            "action_seq": torch.from_numpy(action_seq),
            "wind_seq": torch.from_numpy(wind_seq),
            "active_gt": torch.from_numpy(active_gt),
            "burned_gt": torch.from_numpy(burned_gt),
        }


class NIFCFirelineEvaluator:
    """Evaluator for real USFS/NIFC RDS-2025-0011 fireline outcomes ('Held' vs 'Burned Over')."""

    @staticmethod
    def evaluate_predictions(y_true_burned_over: np.ndarray, y_prob_breach: np.ndarray) -> Dict[str, float]:
        from sklearn.metrics import f1_score, roc_auc_score

        auroc = float(roc_auc_score(y_true_burned_over, y_prob_breach))
        f1 = float(f1_score(y_true_burned_over, (y_prob_breach >= 0.5).astype(int)))
        return {"nifc_breach_auroc": auroc, "nifc_breach_f1": f1}
