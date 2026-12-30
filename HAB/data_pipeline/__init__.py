"""Real-world multi-lake satellite + meteorology data pipeline for SatHAB-WM."""

from .build_real_hab_dataset import LAKE_CONFIGS, build_real_hab_dataset

__all__ = ["LAKE_CONFIGS", "build_real_hab_dataset"]
