"""Unified PyTorch dataset loaders for SatHAB-WM (real multi-lake + paired physics)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


class SatHABRealTSDataset(Dataset):
    """Loads chronological splits (`train`, `val`, `test`, `ood_erie`) built by build_real_hab_dataset.py."""

    def __init__(self, split_npz_path: str, wind_drop_only: bool = False) -> None:
        p = Path(split_npz_path)
        if not p.exists():
            raise FileNotFoundError(f"Split file not found: {p}")
        data = np.load(p, allow_pickle=False)
        idx = np.arange(data["static_ctx"].shape[0])
        if wind_drop_only:
            idx = idx[data["is_wind_drop"] > 0]
        self.indices = idx
        self.static_ctx = data["static_ctx"][idx].astype(np.float32)
        self.intake_value = data["intake_value"][idx].astype(np.float32)
        self.obs_fai = data["obs_fai"][idx].astype(np.float32)
        self.obs_wst = data["obs_wst"][idx].astype(np.float32)
        self.cloud_mask = data["cloud_mask"][idx].astype(np.float32)
        self.met_vec = data["met_vec"][idx].astype(np.float32)
        self.action = data["action"][idx].astype(np.float32)
        self.surf_gt = data["surf_gt"][idx].astype(np.float32)
        self.sub_gt = data["sub_gt"][idx].astype(np.float32)
        self.basin_id = data["basin_id"][idx].astype(np.int64)
        self.is_wind_drop = data["is_wind_drop"][idx].astype(np.int64)
        self.has_sub_gt = data["has_sub_gt"][idx].astype(np.int64)
        if "target_dates" in data:
            self.target_dates = data["target_dates"][idx].astype(str)
        else:
            self.target_dates = np.array(["" for _ in range(len(idx))])

    def __len__(self) -> int:
        return int(self.static_ctx.shape[0])

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        return {
            "static_ctx": torch.from_numpy(self.static_ctx[i]),
            "intake_value": torch.from_numpy(self.intake_value[i]),
            "obs_fai": torch.from_numpy(self.obs_fai[i]),
            "obs_wst": torch.from_numpy(self.obs_wst[i]),
            "cloud_mask": torch.from_numpy(self.cloud_mask[i]),
            "met_vec": torch.from_numpy(self.met_vec[i]),
            "action": torch.from_numpy(self.action[i]),
            "surf_gt": torch.from_numpy(self.surf_gt[i]),
            "sub_gt": torch.from_numpy(self.sub_gt[i]),
            "basin_id": torch.tensor(self.basin_id[i], dtype=torch.long),
            "is_wind_drop": torch.tensor(self.is_wind_drop[i], dtype=torch.long),
            "has_sub_gt": torch.tensor(self.has_sub_gt[i], dtype=torch.long),
            "target_date": str(self.target_dates[i]),
        }


class SatHABPairedPhysicsDataset(Dataset):
    """Loads paired (control vs. skimmer+boom+diversion) episodes from physics_sim/dataset_bridge.py."""

    def __init__(self, npz_path: str, pair_indices: Optional[np.ndarray] = None) -> None:
        data = np.load(npz_path, allow_pickle=False)
        n_pairs = data["static_ctx"].shape[0] // 2
        self.pair_indices = pair_indices if pair_indices is not None else np.arange(n_pairs)
        self.static_ctx = data["static_ctx"].astype(np.float32)
        self.intake_value = data["intake_value"].astype(np.float32)
        self.obs_fai = data["obs_fai"].astype(np.float32)
        self.obs_wst = data["obs_wst"].astype(np.float32)
        self.cloud_mask = data["cloud_mask"].astype(np.float32)
        self.met_vec = data["met_vec"].astype(np.float32)
        self.action = data["action"].astype(np.float32)
        self.surf_gt = data["surf_gt"].astype(np.float32)
        self.sub_gt = data["sub_gt"].astype(np.float32)

    def __len__(self) -> int:
        return int(len(self.pair_indices))

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        p = int(self.pair_indices[idx])
        i0, i1 = 2 * p, 2 * p + 1
        return {
            "static_ctx": torch.from_numpy(self.static_ctx[i0]),
            "intake_value": torch.from_numpy(self.intake_value[i0]),
            "obs_fai_ctrl": torch.from_numpy(self.obs_fai[i0]),
            "obs_wst_ctrl": torch.from_numpy(self.obs_wst[i0]),
            "cloud_ctrl": torch.from_numpy(self.cloud_mask[i0]),
            "met_ctrl": torch.from_numpy(self.met_vec[i0]),
            "action_ctrl": torch.from_numpy(self.action[i0]),
            "surf_ctrl": torch.from_numpy(self.surf_gt[i0]),
            "sub_ctrl": torch.from_numpy(self.sub_gt[i0]),
            "obs_fai_trt": torch.from_numpy(self.obs_fai[i1]),
            "obs_wst_trt": torch.from_numpy(self.obs_wst[i1]),
            "cloud_trt": torch.from_numpy(self.cloud_mask[i1]),
            "met_trt": torch.from_numpy(self.met_vec[i1]),
            "action_trt": torch.from_numpy(self.action[i1]),
            "surf_trt": torch.from_numpy(self.surf_gt[i1]),
            "sub_trt": torch.from_numpy(self.sub_gt[i1]),
            "has_sub_gt": torch.tensor(1, dtype=torch.long),
        }


class HABSyntheticSmokeDataset(Dataset):
    """Zero-IO synthetic dataset for quick GPU/ONNX smoke tests."""

    def __init__(self, num_items: int = 8, seq_len: int = 6, size: int = 64, seed: int = 0) -> None:
        self.num_items = num_items
        self.seq_len = seq_len
        self.size = size
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

    def __len__(self) -> int:
        return self.num_items

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(self.seed * 10007 + idx + 17)
        s = self.size
        t = self.seq_len
        static_ctx = torch.rand(5, s, s, generator=g)
        static_ctx[0] = 1.0  # all water
        intake_val = torch.softmax(torch.rand(s * s, generator=g), dim=0).view(s, s)
        surf_gt = torch.clamp(torch.rand(t, 1, s, s, generator=g) * 0.5, 0.0, 1.0)
        sub_gt = torch.clamp(torch.rand(t, 1, s, s, generator=g) * 0.5, 0.0, 1.0)
        cloud = (torch.rand(t, 1, s, s, generator=g) > 0.7).float()
        return {
            "static_ctx": static_ctx,
            "intake_value": intake_val,
            "obs_fai": surf_gt * (1.0 - cloud),
            "obs_wst": torch.full((t, 1, s, s), 0.65) * (1.0 - cloud),
            "cloud_mask": cloud,
            "met_vec": torch.rand(t, 7, generator=g),
            "action": torch.zeros(t, 3, s, s),
            "surf_gt": surf_gt,
            "sub_gt": sub_gt,
            "has_sub_gt": torch.tensor(1, dtype=torch.long),
            "target_date": f"2023-07-{10 + (idx % 15):02d}",
        }
