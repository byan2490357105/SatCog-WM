"""Route A Real Multi-Lake Satellite + Meteorology Dataset Builder for SatHAB-WM.

Builds standardized 64x64 daily time-series sequences for:
  - Lake Taihu (train/val/test, chronological: 2019-2022 train, 2023 val, 2024-2025 test)
  - Lake Chaohu (train/val/test, chronological)
  - Western Lake Erie (strictly held-out cross-continent OOD test)

Primary satellite source (`--source olci`):
  - Microsoft Planetary Computer STAC (`sentinel-3-olci-wfr-l2-netcdf`), zero API key required.
  - Computes NOAA Wynne Cyanobacteria Index (`CI_cyano`, Oa08/Oa10/Oa11) and `AFAI` (Oa08/Oa11/Oa17),
    plus `chl-nn` and dynamic `wqsf` flag decoding (via NetCDF `flag_meanings` / `flag_masks`).
Secondary / hybrid source (`--source s2` or `--source hybrid`):
  - Sentinel-2 L2A COGs (`sentinel-2-l2a`) via windowed `rasterio` reads, computing Hu (2009) FAI
    from B04 (665 nm), B08 (842 nm), B11 (1610 nm) + SCL cloud/water masks.
Optional NOAA NCCOS archive ingestion (`--erie-nccos-dir`):
  - Directly reads daily Western Lake Erie `CI_cyano` GeoTIFFs when supplied locally.
Meteorology:
  - Open-Meteo Historical Archive API (`https://archive-api.open-meteo.com/v1/archive`),
    converting meteorological wind_direction_10m (blowing FROM, deg CW from North) correctly:
      u_east = -W * sin(theta),  v_north = -W * cos(theta).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None

GRID_SIZE = 64
PC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


@dataclass(frozen=True)
class LakeConfig:
    name: str
    basin_id: int
    role: str  # "train_val_test" or "ood_test"
    bbox: Tuple[float, float, float, float]  # (min_lon, min_lat, max_lon, max_lat)
    intakes_latlon: Tuple[Tuple[float, float], ...]
    nominal_depth_m: float
    tz_offset_hours: int
    utc_overpass_hours: Tuple[int, int]  # local 10:00-14:00 mapped to UTC


LAKE_CONFIGS: Dict[str, LakeConfig] = {
    "taihu": LakeConfig(
        name="taihu",
        basin_id=0,
        role="train_val_test",
        bbox=(119.88, 30.92, 120.62, 31.56),
        intakes_latlon=((31.42, 120.22), (31.45, 120.36)),
        nominal_depth_m=2.0,
        tz_offset_hours=8,
        utc_overpass_hours=(2, 6),  # 10:00-14:00 CST (UTC+8)
    ),
    "chaohu": LakeConfig(
        name="chaohu",
        basin_id=1,
        role="train_val_test",
        bbox=(117.25, 31.40, 117.88, 31.73),
        intakes_latlon=((31.69, 117.36),),
        nominal_depth_m=2.5,
        tz_offset_hours=8,
        utc_overpass_hours=(2, 6),
    ),
    "erie_west": LakeConfig(
        name="erie_west",
        basin_id=2,
        role="ood_test",
        bbox=(-83.52, 41.40, -82.50, 42.06),
        intakes_latlon=((41.70, -83.26),),
        nominal_depth_m=7.4,
        tz_offset_hours=-5,
        utc_overpass_hours=(15, 19),  # 10:00-14:00 EST (UTC-5)
    ),
}


def make_canonical_grid(cfg: LakeConfig, size: int = GRID_SIZE) -> Tuple[np.ndarray, np.ndarray]:
    """Return (lat_grid, lon_grid) with row 0 = North (max_lat) and col 0 = West (min_lon)."""
    min_lon, min_lat, max_lon, max_lat = cfg.bbox
    lats = np.linspace(max_lat, min_lat, size, dtype=np.float64)
    lons = np.linspace(min_lon, max_lon, size, dtype=np.float64)
    lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
    return lat_grid, lon_grid


def met_wind_to_uv(speed_ms: np.ndarray, dir_from_deg_cw_north: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert meteorological wind (blowing FROM, deg CW from North) to (u_east, v_north)."""
    theta = np.deg2rad(dir_from_deg_cw_north)
    u_east = -speed_ms * np.sin(theta)
    v_north = -speed_ms * np.cos(theta)
    return u_east, v_north


def _atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _atomic_save_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _date_list(start_str: str, end_str: str) -> List[str]:
    d0 = date.fromisoformat(start_str)
    d1 = date.fromisoformat(end_str)
    out: List[str] = []
    cur = d0
    while cur <= d1:
        out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def fetch_open_meteo_daily(cfg: LakeConfig, start_date: str, end_date: str) -> Dict[str, np.ndarray]:
    """Fetch hourly Open-Meteo archive meteorology and aggregate to local 10:00-14:00 overpass window."""
    if requests is None:
        raise RuntimeError("`requests` is required to fetch Open-Meteo meteorology.")
    min_lon, min_lat, max_lon, max_lat = cfg.bbox
    lat_c = 0.5 * (min_lat + max_lat)
    lon_c = 0.5 * (min_lon + max_lon)
    params = {
        "latitude": round(lat_c, 4),
        "longitude": round(lon_c, 4),
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "wind_speed_10m,wind_direction_10m,temperature_2m,shortwave_radiation,precipitation",
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }
    payload = None
    last_exc: Optional[Exception] = None
    for attempt in range(3):
        try:
            resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=60)
            resp.raise_for_status()
            payload = resp.json()
            break
        except Exception as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    if payload is None:
        assert last_exc is not None
        raise last_exc
    hourly = payload["hourly"]
    times = hourly["time"]
    ws_h = np.array([v if v is not None else np.nan for v in hourly["wind_speed_10m"]], dtype=np.float64)
    wd_h = np.array([v if v is not None else np.nan for v in hourly["wind_direction_10m"]], dtype=np.float64)
    t2_h = np.array([v if v is not None else np.nan for v in hourly["temperature_2m"]], dtype=np.float64)
    sw_h = np.array([v if v is not None else np.nan for v in hourly["shortwave_radiation"]], dtype=np.float64)
    pr_h = np.array([v if v is not None else np.nan for v in hourly["precipitation"]], dtype=np.float64)
    u_h, v_h = met_wind_to_uv(ws_h, wd_h)

    days = _date_list(start_date, end_date)
    day_to_idx = {d: i for i, d in enumerate(days)}
    n_days = len(days)
    h_lo, h_hi = cfg.utc_overpass_hours

    ws_d = np.full(n_days, np.nan, dtype=np.float64)
    u_d = np.full(n_days, np.nan, dtype=np.float64)
    v_d = np.full(n_days, np.nan, dtype=np.float64)
    t2_d = np.full(n_days, np.nan, dtype=np.float64)
    sw_d = np.full(n_days, np.nan, dtype=np.float64)
    pr_d = np.full(n_days, 0.0, dtype=np.float64)

    buckets: Dict[int, List[int]] = {i: [] for i in range(n_days)}
    day_all: Dict[int, List[int]] = {i: [] for i in range(n_days)}
    for idx, ts in enumerate(times):
        d_str = ts[:10]
        if d_str not in day_to_idx:
            continue
        di = day_to_idx[d_str]
        day_all[di].append(idx)
        hr = int(ts[11:13])
        if h_lo <= hr <= h_hi:
            buckets[di].append(idx)

    for di in range(n_days):
        bi = buckets[di] if buckets[di] else day_all[di]
        if bi:
            u_d[di] = float(np.nanmean(u_h[bi]))
            v_d[di] = float(np.nanmean(v_h[bi]))
            ws_d[di] = float(np.nanmean(ws_h[bi]))
            t2_d[di] = float(np.nanmean(t2_h[bi]))
            sw_d[di] = float(np.nanmean(sw_h[bi]))
        if day_all[di]:
            pr_d[di] = float(np.nansum(pr_h[day_all[di]]))

    # Forward/back fill isolated gaps safely
    for arr, fill in ((ws_d, 3.0), (u_d, 0.0), (v_d, 0.0), (t2_d, 22.0), (sw_d, 350.0)):
        finite = np.isfinite(arr)
        if np.any(finite):
            arr[~finite] = np.interp(np.flatnonzero(~finite), np.flatnonzero(finite), arr[finite])
        else:
            arr[:] = fill

    # Rolling 3-day wind drop: max(0, mean(W[t-3:t-1]) - W[t])
    wind_drop = np.zeros(n_days, dtype=np.float64)
    prev_wind_3d = np.zeros(n_days, dtype=np.float64)
    for i in range(n_days):
        if i == 0:
            prev_w = ws_d[0]
        else:
            prev_w = float(np.mean(ws_d[max(0, i - 3) : i]))
        prev_wind_3d[i] = prev_w
        wind_drop[i] = max(0.0, prev_w - ws_d[i])

    # Exact 7-dim met_vec matching ContinuousHABPhysics.get_met_vec
    met_vec = np.stack(
        [
            np.clip(ws_d / 12.0, 0.0, 1.5),
            np.clip(u_d / 12.0, -1.5, 1.5),
            np.clip(v_d / 12.0, -1.5, 1.5),
            np.clip((t2_d - 10.0) / 25.0, -0.5, 1.5),
            np.clip(sw_d / 900.0, 0.0, 1.5),
            np.clip(wind_drop / 8.0, 0.0, 1.5),
            np.full(n_days, np.clip(cfg.nominal_depth_m / 10.0, 0.0, 1.5), dtype=np.float64),
        ],
        axis=-1,
    ).astype(np.float32)

    return {
        "dates": np.array(days),
        "wind_speed_ms": ws_d.astype(np.float32),
        "prev_wind_3d_ms": prev_wind_3d.astype(np.float32),
        "wind_u": u_d.astype(np.float32),
        "wind_v": v_d.astype(np.float32),
        "temp_c": t2_d.astype(np.float32),
        "sw_rad_wm2": sw_d.astype(np.float32),
        "precip_mm": pr_d.astype(np.float32),
        "met_vec": met_vec,
    }


def _decode_wqsf_bad_mask(wqsf_arr: np.ndarray, var_or_attrs: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Dynamically decode OLCI wqsf bit flags via NetCDF flag_meanings and flag_masks.

    Returns (is_land_mask, is_cloud_or_invalid_mask) as boolean arrays.
    """
    attrs = var_or_attrs if isinstance(var_or_attrs, dict) else getattr(var_or_attrs, "attrs", {})
    meanings_raw = attrs.get("flag_meanings", "")
    masks_raw = attrs.get("flag_masks", None)
    if isinstance(meanings_raw, str):
        meanings = meanings_raw.split()
    else:
        meanings = list(meanings_raw)

    if np.issubdtype(wqsf_arr.dtype, np.integer):
        raw_u = wqsf_arr.astype(np.uint64, copy=False)
    else:
        raw_u = np.nan_to_num(wqsf_arr, nan=0.0).astype(np.uint64)
    is_land_raw = np.zeros(raw_u.shape, dtype=bool)
    is_inland_water = np.zeros(raw_u.shape, dtype=bool)
    is_bad = np.zeros(raw_u.shape, dtype=bool)

    if masks_raw is None or len(meanings) == 0:
        return is_land_raw, is_bad

    masks = np.array(masks_raw, dtype=np.uint64)
    bad_tokens = {
        "CLOUD",
        "CLOUD_AMBIGUOUS",
        "CLOUD_MARGIN",
        "INVALID",
        "COSMETIC",
        "SATURATED",
        "SNOW_ICE",
    }
    inland_tokens = {"FRESH_INLAND_WATER", "INLAND_WATER", "WATER"}
    for name, bit in zip(meanings, masks):
        bit_u = np.uint64(int(bit))
        up = str(name).upper()
        if up in ("LAND", "COASTLINE"):
            is_land_raw |= (raw_u & bit_u) != 0
        if up in inland_tokens:
            is_inland_water |= (raw_u & bit_u) != 0
        if up in bad_tokens:
            is_bad |= (raw_u & bit_u) != 0
    # ESA OLCI L2 WFR sets BOTH LAND and FRESH_INLAND_WATER over lakes; exclude inland water from land mask
    is_land = is_land_raw & (~is_inland_water)
    return is_land, is_bad


def _reproject_swath_to_grid(
    src_lat: np.ndarray,
    src_lon: np.ndarray,
    values: Dict[str, np.ndarray],
    land_mask: np.ndarray,
    bad_mask: np.ndarray,
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
    max_dist_deg: float = 0.012,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Nearest-neighbor KDTree swath binning onto fixed canonical WGS84 grid."""
    h, w = dst_lat.shape
    lat_min, lat_max = float(dst_lat.min()) - 0.05, float(dst_lat.max()) + 0.05
    lon_min, lon_max = float(dst_lon.min()) - 0.05, float(dst_lon.max()) + 0.05
    in_box = (
        np.isfinite(src_lat)
        & np.isfinite(src_lon)
        & (src_lat >= lat_min)
        & (src_lat <= lat_max)
        & (src_lon >= lon_min)
        & (src_lon <= lon_max)
    )
    out_vals = {k: np.full((h, w), np.nan, dtype=np.float32) for k in values}
    out_land = np.zeros((h, w), dtype=bool)
    out_bad = np.ones((h, w), dtype=bool)
    if int(np.sum(in_box)) < 25:
        return out_vals, out_land, out_bad

    pts = np.column_stack([src_lat[in_box], src_lon[in_box]])
    tree = cKDTree(pts)
    query = np.column_stack([dst_lat.ravel(), dst_lon.ravel()])
    dists, nn_idx = tree.query(query, k=1, distance_upper_bound=max_dist_deg)
    hit = np.isfinite(dists) & (nn_idx < len(pts))

    land_flat = land_mask[in_box]
    bad_flat = bad_mask[in_box]
    ol = np.zeros(h * w, dtype=bool)
    ob = np.ones(h * w, dtype=bool)
    ol[hit] = land_flat[nn_idx[hit]]
    ob[hit] = bad_flat[nn_idx[hit]] | ol[hit]
    out_land = ol.reshape(h, w)
    out_bad = ob.reshape(h, w)

    for k, arr in values.items():
        v_flat = arr[in_box]
        dst = np.full(h * w, np.nan, dtype=np.float32)
        dst[hit] = v_flat[nn_idx[hit]].astype(np.float32)
        dst[ol | ob] = np.nan
        out_vals[k] = dst.reshape(h, w)
    return out_vals, out_land, out_bad


_HTTP_LOCAL = threading.local()


def _get_http_session() -> Any:
    assert requests is not None
    sess = getattr(_HTTP_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        _HTTP_LOCAL.session = sess
    return sess


def _strip_query(url: str) -> str:
    return url.split("?", 1)[0]


def _sign_url_with_sas(href: str, sas_token: str) -> str:
    if not sas_token:
        return href
    base = _strip_query(href) if "sig=" in href else href
    sep = "&" if "?" in base else "?"
    return f"{base}{sep}{sas_token.lstrip('?')}"


class _SasTokenManager:
    """Thread-safe Planetary Computer SAS token cache with automatic pre-expiry refresh."""

    def __init__(self, ttl_sec: float = 1200.0) -> None:
        self.ttl_sec = ttl_sec
        self._lock = threading.Lock()
        self._cache: Dict[str, Tuple[str, float]] = {}

    def get_token(self, collection: str, force_refresh: bool = False) -> str:
        if requests is None or not collection:
            return ""
        now = time.monotonic()
        with self._lock:
            entry = self._cache.get(collection)
            if not force_refresh and entry is not None and (now - entry[1]) < self.ttl_sec:
                return entry[0]
            try:
                sess = _get_http_session()
                resp = sess.get(
                    f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{collection}", timeout=30
                )
                resp.raise_for_status()
                tok = str(resp.json().get("token", ""))
                if tok:
                    self._cache[collection] = (tok, time.monotonic())
                return tok
            except Exception:
                return entry[0] if entry is not None else ""

    def sign(self, href: str, collection: Optional[str]) -> str:
        if not collection:
            return href
        tok = self.get_token(collection, force_refresh=False)
        return _sign_url_with_sas(href, tok)


def _download_file(
    url: str,
    dst: Path,
    sas_mgr: Optional[_SasTokenManager] = None,
    collection: Optional[str] = None,
) -> Path:
    assert requests is not None
    sess = _get_http_session()
    last_exc: Optional[Exception] = None
    for attempt in range(3):
        signed_url = sas_mgr.sign(url, collection) if (sas_mgr is not None and collection) else url
        try:
            with sess.get(signed_url, stream=True, timeout=120) as r:
                if r.status_code in (401, 403) and sas_mgr is not None and collection:
                    sas_mgr.get_token(collection, force_refresh=True)
                r.raise_for_status()
                with open(dst, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
            return dst
        except Exception as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _open_xr_dataset(path: Path, mask_and_scale: bool = True) -> Any:
    import xarray as xr

    last_exc: Optional[Exception] = None
    for eng in ("h5netcdf", "netcdf4", None):
        try:
            kw: Dict[str, Any] = {"mask_and_scale": mask_and_scale}
            if eng is not None:
                kw["engine"] = eng
            return xr.open_dataset(path, **kw)
        except Exception as exc:
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def _pick_asset(assets: Dict[str, Any], candidates: List[str]) -> Optional[str]:
    lower_map = {k.lower(): k for k in assets}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _open_netcdf_first_var(
    path: Path, preferred: List[str], as_uint64: bool = False
) -> Tuple[np.ndarray, Dict[str, Any]]:
    with _open_xr_dataset(path, mask_and_scale=(not as_uint64)) as ds:
        chosen = None
        for p in preferred:
            if p in ds.data_vars:
                chosen = p
                break
        if chosen is None:
            chosen = list(ds.data_vars.keys())[0]
        var = ds[chosen]
        attrs = dict(var.attrs)
        if as_uint64:
            arr = np.asarray(var.values).astype(np.uint64, copy=False)
        else:
            arr = np.asarray(var.values, dtype=np.float64)
        return arr, attrs


def _extract_olci_day_item(
    item: Any,
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
    sas_mgr: Optional[_SasTokenManager] = None,
    collection: str = "sentinel-3-olci-wfr-l2-netcdf",
    include_extra_bands: bool = False,
) -> Tuple[Optional[Dict[str, np.ndarray]], Optional[np.ndarray], Optional[np.ndarray], Dict[str, str]]:
    """Download minimal OLCI L2 assets into temp dir, compute CI_cyano/AFAI/chl_nn, and delete temp dir."""
    assets = item.assets
    k_r08 = _pick_asset(assets, ["oa08-reflectance", "Oa08_reflectance"])
    k_r10 = _pick_asset(assets, ["oa10-reflectance", "Oa10_reflectance"])
    k_r11 = _pick_asset(assets, ["oa11-reflectance", "Oa11_reflectance"])
    k_r17 = _pick_asset(assets, ["oa17-reflectance", "Oa17_reflectance"]) if include_extra_bands else None
    k_chl = _pick_asset(assets, ["chl-nn", "chl_nn"]) if include_extra_bands else None
    k_wqsf = _pick_asset(assets, ["wqsf"])
    # Prefer ~150 KB tie-geo-coordinates over ~60 MB full geo-coordinates for 10x faster downloads
    k_geo = _pick_asset(assets, ["tie-geo-coordinates", "tie_geo_coordinates", "geo-coordinates", "geo_coordinates"])
    discovered = {
        "oa08": str(k_r08),
        "oa10": str(k_r10),
        "oa11": str(k_r11),
        "oa17": str(k_r17),
        "chl": str(k_chl),
        "wqsf": str(k_wqsf),
        "geo": str(k_geo),
    }
    if not all([k_r08, k_r10, k_r11, k_wqsf, k_geo]):
        return None, None, None, discovered

    tmp_dir = Path(tempfile.mkdtemp(prefix="sathab_olci_"))
    try:
        # Download tiny geo file FIRST so non-overlapping swaths exit before downloading reflectance bands
        p_geo = _download_file(assets[k_geo].href, tmp_dir / "geo.nc", sas_mgr=sas_mgr, collection=collection)
        with _open_xr_dataset(p_geo) as ds_g:
            if "latitude" in ds_g:
                lat_key = "latitude"
            elif ds_g.data_vars:
                lat_key = list(ds_g.data_vars.keys())[0]
            else:
                lat_key = list(ds_g.coords.keys())[0]
            if "longitude" in ds_g:
                lon_key = "longitude"
            elif len(ds_g.data_vars) > 1:
                lon_key = list(ds_g.data_vars.keys())[1]
            else:
                lon_key = list(ds_g.coords.keys())[1]
            src_lat = np.asarray(ds_g[lat_key].values, dtype=np.float64)
            src_lon = np.asarray(ds_g[lon_key].values, dtype=np.float64)

        lat_min, lat_max = float(dst_lat.min()) - 0.25, float(dst_lat.max()) + 0.25
        lon_min, lon_max = float(dst_lon.min()) - 0.25, float(dst_lon.max()) + 0.25
        if not np.any(
            np.isfinite(src_lat) & np.isfinite(src_lon)
            & (src_lat >= lat_min) & (src_lat <= lat_max)
            & (src_lon >= lon_min) & (src_lon <= lon_max)
        ):
            return None, None, None, discovered

        p_r08 = _download_file(assets[k_r08].href, tmp_dir / "r08.nc", sas_mgr=sas_mgr, collection=collection)
        p_r10 = _download_file(assets[k_r10].href, tmp_dir / "r10.nc", sas_mgr=sas_mgr, collection=collection)
        p_r11 = _download_file(assets[k_r11].href, tmp_dir / "r11.nc", sas_mgr=sas_mgr, collection=collection)
        p_wqsf = _download_file(assets[k_wqsf].href, tmp_dir / "wqsf.nc", sas_mgr=sas_mgr, collection=collection)
        p_r17 = _download_file(assets[k_r17].href, tmp_dir / "r17.nc", sas_mgr=sas_mgr, collection=collection) if k_r17 else None
        p_chl = _download_file(assets[k_chl].href, tmp_dir / "chl.nc", sas_mgr=sas_mgr, collection=collection) if k_chl else None

        r665, _ = _open_netcdf_first_var(p_r08, ["Oa08_reflectance", "oa08_reflectance"])
        r681, _ = _open_netcdf_first_var(p_r10, ["Oa10_reflectance", "oa10_reflectance"])
        r709, _ = _open_netcdf_first_var(p_r11, ["Oa11_reflectance", "oa11_reflectance"])
        wqsf_arr, wqsf_attrs = _open_netcdf_first_var(p_wqsf, ["WQSF", "wqsf"], as_uint64=True)

        # Upsample tie-point lat/lon if only tie-geo-coordinates asset was present
        if src_lat.shape != r665.shape:
            from scipy.ndimage import zoom

            sy = r665.shape[0] / float(src_lat.shape[0])
            sx = r665.shape[1] / float(src_lat.shape[1])
            src_lat = zoom(src_lat, (sy, sx), order=1)
            src_lon = zoom(src_lon, (sy, sx), order=1)

        # Wynne et al. (2008) / NOAA Cyanobacteria Index (CI_cyano):
        # SS(681) = r681 - r665 - (r709 - r665) * (681.25 - 665) / (708.75 - 665)
        # Positive CI_cyano = -SS(681) (higher = denser cyanobacteria surface bloom)
        ss681 = r681 - r665 - (r709 - r665) * ((681.25 - 665.0) / (708.75 - 665.0))
        ci_cyano = np.clip(-ss681, 0.0, 0.08)

        # Alternative Floating Algae Index proxy using 665 / 709 / 865 nm when Oa17 exists
        if p_r17 is not None:
            r865, _ = _open_netcdf_first_var(p_r17, ["Oa17_reflectance", "oa17_reflectance"])
            afai = r709 - (r665 + (r865 - r665) * ((708.75 - 665.0) / (865.0 - 665.0)))
        else:
            afai = ci_cyano.copy()

        if p_chl is not None:
            chl_log, _ = _open_netcdf_first_var(p_chl, ["CHL_NN", "chl_nn"])
            # OLCI CHL_NN is often stored in log10(mg/m^3); convert cautiously
            chl_val = np.where(np.isfinite(chl_log), np.clip(chl_log, -2.0, 3.5), np.nan)
        else:
            chl_val = np.full_like(ci_cyano, np.nan)

        is_land, is_bad = _decode_wqsf_bad_mask(wqsf_arr, wqsf_attrs)
        invalid_refl = (~np.isfinite(r665)) | (~np.isfinite(r681)) | (~np.isfinite(r709))
        is_bad = is_bad | invalid_refl

        grid_vals, out_land, out_bad = _reproject_swath_to_grid(
            src_lat=src_lat,
            src_lon=src_lon,
            values={"ci_cyano": ci_cyano, "afai": afai, "chl_nn": chl_val},
            land_mask=is_land,
            bad_mask=is_bad,
            dst_lat=dst_lat,
            dst_lon=dst_lon,
        )
        meanings_str = str(wqsf_attrs.get("flag_meanings", "")).upper()
        has_inland = any(t in meanings_str for t in ("FRESH_INLAND_WATER", "INLAND_WATER"))
        in_box = (
            np.isfinite(src_lat) & np.isfinite(src_lon)
            & (src_lat >= float(dst_lat.min()) - 0.05) & (src_lat <= float(dst_lat.max()) + 0.05)
            & (src_lon >= float(dst_lon.min()) - 0.05) & (src_lon <= float(dst_lon.max()) + 0.05)
        )
        fin_pct = float(np.mean(np.isfinite(r665[in_box])) * 100.0) if np.any(in_box) else 0.0
        discovered["diag_inland_flag"] = str(has_inland)
        discovered["diag_finite_r665_pct"] = f"{fin_pct:.1f}"
        discovered["diag_land_pct"] = f"{float(np.mean(out_land) * 100.0):.1f}"
        discovered["diag_clear_pct"] = f"{float(np.mean((~out_bad) & (~out_land)) * 100.0):.1f}"
        return grid_vals, out_land, out_bad, discovered
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _extract_s2_day_item(
    item: Any,
    cfg: LakeConfig,
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
    sas_mgr: Optional[_SasTokenManager] = None,
    collection: str = "sentinel-2-l2a",
) -> Tuple[Optional[Dict[str, np.ndarray]], Optional[np.ndarray], Optional[np.ndarray], Dict[str, str]]:
    """Compute exact Hu (2009) FAI from Sentinel-2 L2A COGs via WarpedVRT overview reads + SCL-first skip."""
    import rasterio
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import Resampling

    assets = item.assets
    k_b04 = _pick_asset(assets, ["B04", "red"])
    k_b08 = _pick_asset(assets, ["B08", "nir"])
    k_b11 = _pick_asset(assets, ["B11", "swir16"])
    k_scl = _pick_asset(assets, ["SCL", "scl"])
    discovered = {"b04": str(k_b04), "b08": str(k_b08), "b11": str(k_b11), "scl": str(k_scl)}
    if not all([k_b04, k_b08, k_b11, k_scl]):
        return None, None, None, discovered

    h, w = dst_lat.shape
    min_lon, min_lat, max_lon, max_lat = cfg.bbox
    dst_transform = rasterio.transform.from_bounds(min_lon, min_lat, max_lon, max_lat, w, h)

    env_opts = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff",
        "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
        "GDAL_HTTP_MULTIPLEX": "YES",
        "GDAL_HTTP_MAX_RETRY": "3",
        "GDAL_HTTP_RETRY_DELAY": "1",
        "VSI_CACHE": "TRUE",
    }

    def _read_to_grid(href: str, is_mask: bool = False) -> np.ndarray:
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            signed_href = sas_mgr.sign(href, collection) if sas_mgr is not None else href
            try:
                with rasterio.open(signed_href) as src:
                    src_nd = 0 if src.nodata is None else src.nodata
                    with WarpedVRT(
                        src,
                        crs="EPSG:4326",
                        transform=dst_transform,
                        width=w,
                        height=h,
                        resampling=Resampling.nearest if is_mask else Resampling.bilinear,
                        src_nodata=src_nd,
                        nodata=0,
                    ) as vrt:
                        arr = vrt.read(1).astype(np.float32)
                if not is_mask:
                    arr = np.where(arr <= 0.0, np.nan, arr)
                return arr
            except Exception as exc:
                last_exc = exc
                if sas_mgr is not None and ("403" in str(exc) or "401" in str(exc)):
                    sas_mgr.get_token(collection, force_refresh=True)
                if attempt < 2:
                    time.sleep(1.2 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    # Share one rasterio.Env across all 4 bands of this tile (reuses GDAL VSI_CACHE & HTTP connections)
    with rasterio.Env(**env_opts):
        # Read tiny 20m SCL overview FIRST; skip 10m B04/B08/B11 downloads on 100% clouded/nodata/land tiles
        scl = _read_to_grid(assets[k_scl].href, is_mask=True).astype(np.int32)
        # Sentinel-2 SCL: 6=Water, 4/5=Veg/Bare (land), 3/8/9/10/11=Shadow/Cloud/Cirrus/Snow
        # Note: Sen2Cor routinely classifies dense floating cyanobacteria scums over water as SCL=4 (Vegetation),
        # so is_land votes seasonal water_mask while SCL=4 is NOT masked as bad (true land is masked later by ~water_mask).
        is_land = np.isin(scl, [4, 5])
        scl_bad = np.isin(scl, [0, 1, 2, 3, 5, 7, 8, 9, 10, 11])
        if not np.any(~scl_bad):
            nan_grid = np.full((h, w), np.nan, dtype=np.float32)
            discovered["diag_inland_flag"] = "S2_SCL"
            discovered["diag_finite_r665_pct"] = "0.0"
            discovered["diag_land_pct"] = f"{float(np.mean(is_land) * 100.0):.1f}"
            discovered["diag_clear_pct"] = "0.0"
            return {"afai": nan_grid, "ci_cyano": nan_grid.copy(), "chl_nn": nan_grid.copy()}, is_land, np.ones((h, w), dtype=bool), discovered

        b04 = _read_to_grid(assets[k_b04].href) * 0.0001
        b08 = _read_to_grid(assets[k_b08].href) * 0.0001
        b11 = _read_to_grid(assets[k_b11].href) * 0.0001

    invalid_refl = (~np.isfinite(b04)) | (~np.isfinite(b08)) | (~np.isfinite(b11))
    is_bad = scl_bad | invalid_refl

    # Hu (2009) FAI: R_nir - [R_red + (R_swir - R_red) * (842 - 665) / (1610 - 665)]
    lam_factor = (842.0 - 665.0) / (1610.0 - 665.0)
    fai = b08 - (b04 + (b11 - b04) * lam_factor)
    fai = np.where(is_bad, np.nan, fai).astype(np.float32)
    ci_cyano = np.where(is_bad, np.nan, np.clip(fai, 0.0, 0.4)).astype(np.float32)
    discovered["diag_inland_flag"] = "S2_SCL"
    discovered["diag_finite_r665_pct"] = f"{float(np.mean(np.isfinite(b04)) * 100.0):.1f}"
    discovered["diag_land_pct"] = f"{float(np.mean(is_land) * 100.0):.1f}"
    discovered["diag_clear_pct"] = f"{float(np.mean((~is_bad) & (~is_land)) * 100.0):.1f}"
    return {"afai": fai, "ci_cyano": ci_cyano, "chl_nn": np.full((h, w), np.nan, dtype=np.float32)}, is_land, is_bad, discovered


def _ingest_erie_nccos_tiffs(nccos_dir: Path, days: List[str], cfg: LakeConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Optional ingestion of official NOAA NCCOS Western Lake Erie daily CI_cyano GeoTIFFs."""
    import rasterio
    from rasterio.warp import Resampling, reproject

    n_days = len(days)
    ci_stack = np.full((n_days, GRID_SIZE, GRID_SIZE), np.nan, dtype=np.float32)
    cloud_stack = np.ones((n_days, GRID_SIZE, GRID_SIZE), dtype=np.float32)
    land_votes = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int32)
    obs_votes = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int32)

    min_lon, min_lat, max_lon, max_lat = cfg.bbox
    dst_transform = rasterio.transform.from_bounds(min_lon, min_lat, max_lon, max_lat, GRID_SIZE, GRID_SIZE)
    tifs = sorted(nccos_dir.rglob("*.tif")) + sorted(nccos_dir.rglob("*.tiff"))
    day_idx = {d.replace("-", ""): i for i, d in enumerate(days)}

    for tif in tifs:
        digits = "".join(ch for ch in tif.stem if ch.isdigit())
        matched_i = None
        for d_key, i in day_idx.items():
            if d_key in digits:
                matched_i = i
                break
        if matched_i is None:
            continue
        dst = np.full((GRID_SIZE, GRID_SIZE), np.nan, dtype=np.float32)
        with rasterio.open(tif) as src:
            reproject(
                source=rasterio.band(src, 1),
                destination=dst,
                dst_transform=dst_transform,
                dst_crs="EPSG:4326",
                resampling=Resampling.nearest,
                src_nodata=src.nodata,
                dst_nodata=np.nan,
            )
        # Standard NOAA CI_cyano uint8 GeoTIFF encoding: 0=no bloom, 1..249=10^((DN-250)/...); 252=land, 253=cloud
        is_land = dst == 252
        is_cloud = (dst >= 253) | (~np.isfinite(dst))
        land_votes += is_land.astype(np.int32)
        obs_votes += (~is_cloud).astype(np.int32)
        ci_val = np.where((~is_land) & (~is_cloud) & (dst <= 249), np.clip(dst / 249.0, 0.0, 1.0), np.nan)
        ci_stack[matched_i] = ci_val.astype(np.float32)
        cloud_stack[matched_i] = (is_land | is_cloud).astype(np.float32)

    water_mask = np.where(obs_votes > 0, (land_votes / np.maximum(1, obs_votes)) < 0.45, True)
    return ci_stack, cloud_stack, water_mask


def _bbox_overlap_frac(item_bbox: Any, target_bbox: Tuple[float, float, float, float]) -> float:
    if not item_bbox or len(item_bbox) < 4:
        return 1.0
    ix0, iy0, ix1, iy1 = float(item_bbox[0]), float(item_bbox[1]), float(item_bbox[2]), float(item_bbox[3])
    tx0, ty0, tx1, ty1 = target_bbox
    ox = max(0.0, min(ix1, tx1) - max(ix0, tx0))
    oy = max(0.0, min(iy1, ty1) - max(iy0, ty0))
    area = max(1e-8, (tx1 - tx0) * (ty1 - ty0))
    return min(1.0, (ox * oy) / area)


def _dedup_daily_items(
    items: List[Any],
    day_to_idx: Dict[str, int],
    target_bbox: Tuple[float, float, float, float],
    max_per_day: Optional[int] = None,
) -> List[Any]:
    by_day: Dict[str, List[Tuple[float, float, Any]]] = {}
    for it in items:
        dt_str = it.datetime.strftime("%Y-%m-%d") if it.datetime else ""
        if dt_str not in day_to_idx:
            continue
        ov = _bbox_overlap_frac(getattr(it, "bbox", None), target_bbox)
        cc = float((getattr(it, "properties", None) or {}).get("eo:cloud_cover", 50.0) or 50.0)
        if max_per_day is not None and cc >= 92.0:
            continue
        by_day.setdefault(dt_str, []).append((ov, -cc, it))

    selected: List[Any] = []
    for dt_str in sorted(by_day.keys()):
        cands = sorted(by_day[dt_str], key=lambda x: (x[0], x[1]), reverse=True)
        if max_per_day is not None:
            keep_n = min(max_per_day, len(cands))
        else:
            keep_n = 1 if cands[0][0] >= 0.85 else min(2, len(cands))
        selected.extend(c[2] for c in cands[:keep_n])
    return selected


def _fetch_lake_satellite_stack(
    cfg: LakeConfig,
    days: List[str],
    source: str,
    max_items_per_year: int = 450,
    erie_nccos_dir: Optional[str] = None,
    workers: int = 10,
    include_extra_bands: bool = False,
) -> Dict[str, Any]:
    n_days = len(days)
    day_to_idx = {d: i for i, d in enumerate(days)}
    dst_lat, dst_lon = make_canonical_grid(cfg, GRID_SIZE)

    ci_stack = np.full((n_days, GRID_SIZE, GRID_SIZE), np.nan, dtype=np.float32)
    afai_stack = np.full((n_days, GRID_SIZE, GRID_SIZE), np.nan, dtype=np.float32)
    chl_stack = np.full((n_days, GRID_SIZE, GRID_SIZE), np.nan, dtype=np.float32)
    cloud_stack = np.ones((n_days, GRID_SIZE, GRID_SIZE), dtype=np.float32)
    day_land = np.zeros((n_days, GRID_SIZE, GRID_SIZE), dtype=bool)
    day_obs = np.zeros((n_days, GRID_SIZE, GRID_SIZE), dtype=bool)
    valid_scene_count = 0
    discovered_assets: Dict[str, str] = {}

    if cfg.name == "erie_west" and erie_nccos_dir and Path(erie_nccos_dir).is_dir():
        ci_stack, cloud_stack, water_mask = _ingest_erie_nccos_tiffs(Path(erie_nccos_dir), days, cfg)
        afai_stack = ci_stack.copy()
        valid_scene_count = int(np.sum(np.any(np.isfinite(ci_stack), axis=(1, 2))))
        return {
            "ci_cyano": ci_stack,
            "afai": afai_stack,
            "chl_nn": chl_stack,
            "cloud_mask": cloud_stack,
            "water_mask": water_mask,
            "valid_scene_count": valid_scene_count,
            "discovered_assets": {"source": "noaa_nccos_local_geotiff"},
        }

    from pystac_client import Client

    # Do NOT pre-sign 250+ STAC items at t=0 (Azure SAS expires after 45 min); sign per-download with 20-min auto-refresh.
    catalog = Client.open(PC_STAC_URL)
    sas_mgr = _SasTokenManager(ttl_sec=1200.0)
    dt_range = f"{days[0]}/{days[-1]}"

    def _query_and_fill(collection: str) -> None:
        nonlocal valid_scene_count, discovered_assets
        col_max_items = max(max_items_per_year, 1200) if (collection == "sentinel-2-l2a" and max_items_per_year > 100) else max_items_per_year
        search = catalog.search(
            collections=[collection],
            bbox=list(cfg.bbox),
            datetime=dt_range,
            max_items=col_max_items,
        )
        raw_items = list(search.items())
        items = _dedup_daily_items(
            raw_items, day_to_idx, cfg.bbox, max_per_day=4 if collection == "sentinel-2-l2a" else None
        )
        print(
            f"    [stac] {cfg.name} {collection}: found {len(raw_items)} items -> kept {len(items)} after per-day dedup",
            flush=True,
        )

        def _fetch_one(item: Any) -> Tuple[str, Optional[Dict[str, np.ndarray]], Optional[np.ndarray], Optional[np.ndarray], Dict[str, str]]:
            dt_str = item.datetime.strftime("%Y-%m-%d") if item.datetime else ""
            if dt_str not in day_to_idx:
                return "", None, None, None, {}
            try:
                if collection == "sentinel-3-olci-wfr-l2-netcdf":
                    gvals, is_land, is_bad, disc = _extract_olci_day_item(
                        item, dst_lat, dst_lon, sas_mgr=sas_mgr, collection=collection, include_extra_bands=include_extra_bands
                    )
                    return dt_str, gvals, is_land, is_bad, disc
                gvals, is_land, is_bad, disc = _extract_s2_day_item(
                    item, cfg, dst_lat, dst_lon, sas_mgr=sas_mgr, collection=collection
                )
                return dt_str, gvals, is_land, is_bad, disc
            except Exception as exc:  # keep long multi-year jobs resilient to single bad granule
                print(f"    [warn] {cfg.name} {dt_str} ({item.id}): {exc}", flush=True)
                return dt_str, None, None, None, {}

        if workers > 1 and len(items) > 1:
            extracted = []
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_fetch_one, it) for it in items]
                for done_i, f in enumerate(as_completed(futs), start=1):
                    extracted.append(f.result())
                    if done_i % 40 == 0 or done_i == len(items):
                        print(f"    [progress] {cfg.name} {done_i}/{len(items)} scenes", flush=True)
        else:
            extracted = [_fetch_one(it) for it in items]

        # Deterministic sort by date before pixel-level mosaicking of clear observations
        extracted.sort(key=lambda x: x[0])
        for dt_str, gvals, is_land, is_bad, disc in extracted:
            if not dt_str or gvals is None or is_land is None or is_bad is None:
                continue
            if disc and not discovered_assets:
                discovered_assets = {k: v for k, v in disc.items() if not k.startswith("diag_")}
                print(
                    f"    [diag] {cfg.name} first granule ({dt_str}): inland_flag={disc.get('diag_inland_flag')}, "
                    f"finite_r665={disc.get('diag_finite_r665_pct')}%, land={disc.get('diag_land_pct')}%, "
                    f"clear_water={disc.get('diag_clear_pct')}%",
                    flush=True,
                )
            di = day_to_idx[dt_str]
            valid_scene_count += 1
            ci_tile = gvals["ci_cyano"]
            afai_tile = gvals["afai"]
            if source == "hybrid" and collection == "sentinel-2-l2a":
                # Align S2 Hu-FAI scale (0.15) onto OLCI CI_cyano scale (0.035)
                ci_tile = ci_tile * (0.035 / 0.15)
                afai_tile = afai_tile * (0.035 / 0.15)
            new_clear = (~is_bad) & (~is_land) & np.isfinite(ci_tile)
            fill_px = new_clear & (cloud_stack[di] >= 0.5)
            if np.any(fill_px):
                ci_stack[di][fill_px] = ci_tile[fill_px]
                afai_stack[di][fill_px] = afai_tile[fill_px]
                chl_stack[di][fill_px] = gvals["chl_nn"][fill_px]
                cloud_stack[di][fill_px] = 0.0
            day_land[di] |= is_land
            day_obs[di] |= (is_land | new_clear)

    if source in ("olci", "hybrid"):
        _query_and_fill("sentinel-3-olci-wfr-l2-netcdf")
    if source in ("s2", "hybrid"):
        _query_and_fill("sentinel-2-l2a")

    land_votes = day_land.sum(axis=0).astype(np.int32)
    clear_or_land_votes = day_obs.sum(axis=0).astype(np.int32)
    if valid_scene_count > 0:
        water_mask = np.where(clear_or_land_votes > 0, (land_votes / np.maximum(1, clear_or_land_votes)) < 0.45, True)
    else:
        water_mask = np.ones((GRID_SIZE, GRID_SIZE), dtype=bool)
    cloud_stack[:, ~water_mask] = 1.0
    return {
        "ci_cyano": ci_stack,
        "afai": afai_stack,
        "chl_nn": chl_stack,
        "cloud_mask": cloud_stack,
        "water_mask": water_mask,
        "valid_scene_count": valid_scene_count,
        "discovered_assets": discovered_assets,
    }


def _build_static_ctx_real(cfg: LakeConfig, water_mask: np.ndarray, ci_stack: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    dst_lat, dst_lon = make_canonical_grid(cfg, GRID_SIZE)
    wm = water_mask.astype(np.float32)
    depth_norm = np.where(water_mask, np.clip(cfg.nominal_depth_m / 10.0, 0.0, 1.0), 0.0).astype(np.float32)
    shore_dist = distance_transform_edt(water_mask).astype(np.float32)
    shore_norm = shore_dist / max(1.0, float(shore_dist.max()))

    intake = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float64)
    for ilat, ilon in cfg.intakes_latlon:
        dist2 = (dst_lat - ilat) ** 2 + (dst_lon - ilon) ** 2
        intake += np.exp(-0.5 * dist2 / (0.045 ** 2))
    intake *= water_mask
    if float(intake.sum()) <= 1e-8:
        intake = water_mask.astype(np.float64)
    intake_norm_sum = (intake / float(intake.sum())).astype(np.float32)
    intake_ctx = (intake / max(1e-8, float(intake.max()))).astype(np.float32)

    valid_any = np.any(np.isfinite(ci_stack), axis=0)
    chronic = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    if np.any(valid_any):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean_ci = np.nanmean(ci_stack, axis=0)
        mean_ci = np.nan_to_num(mean_ci, nan=0.0)
        p95 = max(1e-5, float(np.percentile(mean_ci[water_mask], 95)) if np.any(water_mask) else 1e-5)
        chronic = np.where(water_mask, np.clip(mean_ci / p95, 0.0, 1.0), 0.0).astype(np.float32)

    static_ctx = np.stack([wm, depth_norm, shore_norm, intake_ctx, chronic], axis=0).astype(np.float32)
    return static_ctx, intake_norm_sum


def _split_from_year(cfg: LakeConfig, year: int) -> str:
    if cfg.role == "ood_test":
        return "ood_erie"
    if year <= 2022:
        return "train"
    if year == 2023:
        return "val"
    return "test"


def _bin_year_cadence(
    year_npz: Dict[str, np.ndarray],
    wm: np.ndarray,
    cadence_days: int,
) -> Dict[str, np.ndarray]:
    """Composite daily satellite & meteorology stacks into `cadence_days`-day bins."""
    if cadence_days <= 1:
        return year_npz
    ci = year_npz["ci_cyano"]
    afai = year_npz["afai"]
    cloud = year_npz["cloud_mask"]
    met_vec = year_npz["met_vec"]
    ws = year_npz["wind_speed_ms"]
    prev_w3 = year_npz["prev_wind_3d_ms"]
    temp = year_npz["temp_c"]
    dates = np.asarray(year_npz["dates"]).astype(str)

    n_days, h, w = ci.shape
    n_bins = n_days // cadence_days
    if n_bins < 2:
        return year_npz

    b_ci = np.full((n_bins, h, w), np.nan, dtype=np.float32)
    b_afai = np.full((n_bins, h, w), np.nan, dtype=np.float32)
    b_cl = np.ones((n_bins, h, w), dtype=np.float32)
    b_met = np.zeros((n_bins, met_vec.shape[1]), dtype=np.float32)
    b_ws = np.zeros(n_bins, dtype=np.float32)
    b_pw3 = np.zeros(n_bins, dtype=np.float32)
    b_temp = np.zeros(n_bins, dtype=np.float32)
    b_dates = np.empty(n_bins, dtype=dates.dtype)

    for bi in range(n_bins):
        s0, s1 = bi * cadence_days, (bi + 1) * cadence_days
        last_clear_di: Optional[int] = None
        for di in range(s0, s1):
            m = (cloud[di] < 0.5) & wm & np.isfinite(ci[di])
            if np.any(m):
                b_ci[bi][m] = ci[di][m]
                b_afai[bi][m] = afai[di][m]
                b_cl[bi][m] = 0.0
                if np.sum(m) >= 20:
                    last_clear_di = di
        ref_di = last_clear_di if last_clear_di is not None else (s1 - 1)
        prev_peak = float(max(prev_w3[ref_di], np.max(ws[max(0, ref_di - 5) : max(1, ref_di)])))
        b_dates[bi] = dates[ref_di]
        b_ws[bi] = float(ws[ref_di])
        b_pw3[bi] = prev_peak
        b_temp[bi] = float(temp[ref_di])
        m_row = met_vec[ref_di].copy()
        m_row[5] = np.clip(max(0.0, prev_peak - float(ws[ref_di])) / 8.0, 0.0, 1.5)
        b_met[bi] = m_row

    return {
        "ci_cyano": b_ci,
        "afai": b_afai,
        "cloud_mask": b_cl,
        "met_vec": b_met,
        "wind_speed_ms": b_ws,
        "prev_wind_3d_ms": b_pw3,
        "temp_c": b_temp,
        "dates": b_dates,
    }


def _window_lake_year(
    cfg: LakeConfig,
    year_npz: Dict[str, np.ndarray],
    static_ctx: np.ndarray,
    intake_val: np.ndarray,
    seq_len: int = 8,
    stride: int = 2,
    min_valid_frames: int = 2,
    bloom_scale: float = 0.035,
    require_clear_target: bool = False,
    cadence_days: int = 1,
) -> Dict[str, np.ndarray]:
    wm = static_ctx[0] > 0.5
    src_npz = _bin_year_cadence(year_npz, wm, cadence_days)
    ci = src_npz["ci_cyano"]          # (D, 64, 64)
    afai = src_npz["afai"]
    cloud = src_npz["cloud_mask"]     # (D, 64, 64)
    met_vec = src_npz["met_vec"]      # (D, 7)
    ws = src_npz["wind_speed_ms"]     # (D,)
    prev_w3 = src_npz["prev_wind_3d_ms"]
    temp = src_npz["temp_c"]          # (D,)
    dates = np.asarray(src_npz["dates"]).astype(str)
    n_days = ci.shape[0]

    # Normalize optical bloom signal using a fixed cross-year physical scale (prevents year-to-year drift)
    bloom_raw = np.where(np.isfinite(ci), ci, afai)
    scale = max(1e-4, float(bloom_scale))
    bloom_norm = np.clip(np.nan_to_num(bloom_raw, nan=0.0) / scale, 0.0, 1.0).astype(np.float32)

    samples_static, samples_intake = [], []
    samples_fai, samples_wst, samples_cloud, samples_met = [], [], [], []
    samples_action, samples_surf, samples_sub = [], [], []
    samples_basin, samples_wd, samples_has_sub = [], [], []
    samples_wdates, samples_tdates = [], []

    for start in range(0, max(0, n_days - seq_len + 1), stride):
        end = start + seq_len
        cl_w = cloud[start:end].copy()
        cl_w[:, ~wm] = 1.0
        clear_frac_per_day = np.array([float(np.mean(cl_w[t][wm] < 0.5)) if np.any(wm) else 0.0 for t in range(seq_len)])
        if int(np.sum(clear_frac_per_day >= 0.15)) < min_valid_frames:
            continue
        if require_clear_target and clear_frac_per_day[-1] < 0.10:
            continue

        surf_w = bloom_norm[start:end, None, :, :]
        fai_w = np.where(cl_w[:, None, :, :] < 0.5, surf_w, 0.0).astype(np.float32)
        wst_val = np.clip((temp[start:end] - 10.0) / 25.0, 0.0, 1.5).astype(np.float32)
        wst_w = np.broadcast_to(wst_val[:, None, None, None], (seq_len, 1, GRID_SIZE, GRID_SIZE)).copy()
        wst_w = np.where(cl_w[:, None, :, :] < 0.5, wst_w, 0.0).astype(np.float32)

        # Wind-drop surfacing tag: prior peak wind > 3.5 m/s dropping >= 1.2 m/s to <= 3.8 m/s with observed bloom jump
        is_wd = 0
        for t in range(1, seq_len):
            di = start + t
            if prev_w3[di] > 3.5 and ws[di] <= 3.8 and (prev_w3[di] - ws[di]) >= 1.2 and np.any(cl_w[t] < 0.5):
                m_cur = float(np.mean(fai_w[t, 0][cl_w[t] < 0.5]))
                prev_clear_idx = next((tp for tp in range(t - 1, -1, -1) if np.any(cl_w[tp] < 0.5)), None)
                if prev_clear_idx is not None:
                    m_prev = float(np.mean(fai_w[prev_clear_idx, 0][cl_w[prev_clear_idx] < 0.5]))
                    if m_cur > m_prev + 0.02:
                        is_wd = 1
                        break
                elif m_cur > 0.08:
                    is_wd = 1
                    break

        samples_static.append(static_ctx)
        samples_intake.append(intake_val)
        samples_fai.append(fai_w)
        samples_wst.append(wst_w)
        samples_cloud.append(cl_w[:, None, :, :].astype(np.float32))
        samples_met.append(met_vec[start:end].astype(np.float32))
        samples_action.append(np.zeros((seq_len, 3, GRID_SIZE, GRID_SIZE), dtype=np.float32))
        samples_surf.append(surf_w.astype(np.float32))
        samples_sub.append(np.zeros_like(surf_w, dtype=np.float32))
        samples_basin.append(cfg.basin_id)
        samples_wd.append(is_wd)
        samples_has_sub.append(0)
        samples_wdates.append(dates[start:end])
        samples_tdates.append(str(dates[end - 1]))

    if not samples_static:
        return {}
    return {
        "static_ctx": np.stack(samples_static, axis=0),
        "intake_value": np.stack(samples_intake, axis=0),
        "obs_fai": np.stack(samples_fai, axis=0),
        "obs_wst": np.stack(samples_wst, axis=0),
        "cloud_mask": np.stack(samples_cloud, axis=0),
        "met_vec": np.stack(samples_met, axis=0),
        "action": np.stack(samples_action, axis=0),
        "surf_gt": np.stack(samples_surf, axis=0),
        "sub_gt": np.stack(samples_sub, axis=0),
        "basin_id": np.array(samples_basin, dtype=np.int64),
        "is_wind_drop": np.array(samples_wd, dtype=np.int64),
        "has_sub_gt": np.array(samples_has_sub, dtype=np.int64),
        "window_dates": np.stack(samples_wdates, axis=0),
        "target_dates": np.array(samples_tdates),
    }


def _save_audit_plot(manifest: Dict[str, Any], out_png: Path) -> None:
    lakes = manifest.get("lakes", {})
    if not lakes:
        return
    names = list(lakes.keys())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=140)
    scenes = [lakes[k]["valid_scene_count"] for k in names]
    clear_pct = [lakes[k]["mean_clear_water_pct"] for k in names]
    axes[0].bar(names, scenes, color=["#16a085", "#2980b9", "#e67e22"][: len(names)])
    axes[0].set_title("Valid Satellite Overpasses per Lake")
    axes[0].set_ylabel("Matched Scenes")
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(names, clear_pct, color=["#1abc9c", "#3498db", "#f39c12"][: len(names)])
    axes[1].set_title("Mean Clear-Water Coverage (%)")
    axes[1].set_ylabel("Clear Water Pixels (%)")
    axes[1].set_ylim(0, 100)
    axes[1].grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def build_real_hab_dataset(
    out_dir: str,
    lakes: List[str],
    years: List[int],
    season_mmdd: Tuple[str, str] = ("05-01", "10-31"),
    source: str = "olci",
    seq_len: int = 8,
    stride: int = 2,
    erie_nccos_dir: Optional[str] = None,
    sanity_check_only: bool = False,
    resume: bool = True,
    workers: int = 10,
    include_extra_bands: bool = False,
    cadence_days: int = 0,
    offline_rewindow_only: bool = False,
) -> Path:
    out_root = Path(out_dir)
    cache_dir = out_root / "raw_cache"
    split_dir = out_root / "splits"
    cache_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    if sanity_check_only:
        years = [2023]
        season_mmdd = ("07-10", "07-23")  # 14-day summer bloom probe

    eff_cadence = cadence_days if cadence_days > 0 else (3 if source == "s2" else 1)
    manifest: Dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "cadence_days": eff_cadence,
        "sanity_check_only": sanity_check_only,
        "years": years,
        "season_mmdd": list(season_mmdd),
        "lakes": {},
        "splits": {},
    }

    split_buckets: Dict[str, List[Dict[str, np.ndarray]]] = {
        "train": [],
        "val": [],
        "test": [],
        "ood_erie": [],
    }

    for lake_key in lakes:
        cfg = LAKE_CONFIGS[lake_key]
        print(f"\n=== Processing lake: {cfg.name} (role={cfg.role}) ===")
        year_ci_for_prior: List[np.ndarray] = []
        wm_votes = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int32)
        wm_valid_years = 0
        total_scenes = 0
        clear_ratios: List[float] = []
        disc_assets: Dict[str, str] = {}
        loaded_years: Dict[int, Dict[str, np.ndarray]] = {}

        for yr in years:
            start_d = f"{yr}-{season_mmdd[0]}"
            end_d = f"{yr}-{season_mmdd[1]}"
            npz_path = cache_dir / f"{cfg.name}_{yr}.npz"
            if offline_rewindow_only:
                if not npz_path.exists():
                    raise FileNotFoundError(f"Offline rewindow requested but missing cache: {npz_path}")
                print(f"  [offline] Loading cached {npz_path.name}")
                loaded = dict(np.load(npz_path, allow_pickle=False))
                loaded_years[yr] = loaded
            elif resume and npz_path.exists() and not sanity_check_only:
                print(f"  [resume] Loading cached {npz_path.name}")
                loaded = dict(np.load(npz_path, allow_pickle=False))
                loaded_years[yr] = loaded
            else:
                days = _date_list(start_d, end_d)
                print(f"  [fetch] {cfg.name} {start_d}..{end_d} ({len(days)} days, source={source})", flush=True)
                met = fetch_open_meteo_daily(cfg, start_d, end_d)
                sat = _fetch_lake_satellite_stack(
                    cfg,
                    days,
                    source=source,
                    max_items_per_year=60 if sanity_check_only else 450,
                    erie_nccos_dir=erie_nccos_dir,
                    workers=workers,
                    include_extra_bands=include_extra_bands,
                )
                loaded = {
                    **met,
                    "ci_cyano": sat["ci_cyano"],
                    "afai": sat["afai"],
                    "chl_nn": sat["chl_nn"],
                    "cloud_mask": sat["cloud_mask"],
                    "water_mask": sat["water_mask"].astype(np.uint8),
                    "valid_scene_count": np.array([sat["valid_scene_count"]], dtype=np.int64),
                }
                if not sanity_check_only:
                    _atomic_save_npz(npz_path, **loaded)
                loaded_years[yr] = loaded
                if sat["discovered_assets"]:
                    disc_assets = sat["discovered_assets"]

            wm_yr = loaded["water_mask"].astype(bool)
            sc = int(loaded["valid_scene_count"][0])
            if sc > 0:
                wm_votes += wm_yr.astype(np.int32)
                wm_valid_years += 1
            total_scenes += sc
            # Strictly prevent future/test-year leakage in chronic_bloom_prior:
            # use ONLY training years (<=2022) for train_val_test lakes, and zero prior for OOD lakes.
            if cfg.role != "ood_test" and yr <= 2022:
                year_ci_for_prior.append(loaded["ci_cyano"])
            if np.any(wm_yr):
                cl = loaded["cloud_mask"][:, wm_yr]
                clear_ratios.append(float(np.mean(cl < 0.5) * 100.0))

        wm_final = (wm_votes >= max(1, (wm_valid_years + 1) // 2)) if wm_valid_years > 0 else np.ones((GRID_SIZE, GRID_SIZE), dtype=bool)
        if not np.any(wm_final):
            wm_final = np.ones((GRID_SIZE, GRID_SIZE), dtype=bool)
        if year_ci_for_prior:
            ci_all = np.concatenate(year_ci_for_prior, axis=0)
        elif cfg.role != "ood_test" and loaded_years:
            first_yr = sorted(loaded_years.keys())[0]
            ci_all = loaded_years[first_yr]["ci_cyano"]
        else:
            ci_all = np.zeros((1, GRID_SIZE, GRID_SIZE), dtype=np.float32)
        static_ctx, intake_val = _build_static_ctx_real(cfg, wm_final, ci_all)

        mean_clear = float(np.mean(clear_ratios)) if clear_ratios else 0.0
        manifest["lakes"][cfg.name] = {
            "role": cfg.role,
            "bbox": list(cfg.bbox),
            "valid_scene_count": total_scenes,
            "mean_clear_water_pct": round(mean_clear, 2),
            "water_pixel_frac": round(float(np.mean(wm_final)), 3),
            "discovered_assets": disc_assets,
        }
        print(f"  [summary] {cfg.name}: scenes={total_scenes}, mean_clear={mean_clear:.1f}%, assets={disc_assets}", flush=True)

        if not sanity_check_only:
            fixed_scale = 1.0 if (cfg.name == "erie_west" and erie_nccos_dir) else (0.15 if source == "s2" else 0.035)
            eff_stride = 1 if (source == "s2" or eff_cadence > 1) else stride
            for yr, ydata in loaded_years.items():
                sp = _split_from_year(cfg, yr)
                req_target = (source == "s2" or eff_cadence > 1) and (sp != "train")
                win = _window_lake_year(
                    cfg, ydata, static_ctx, intake_val, seq_len=seq_len, stride=eff_stride,
                    bloom_scale=fixed_scale, require_clear_target=req_target, cadence_days=eff_cadence,
                )
                if win:
                    split_buckets[sp].append(win)

    if not sanity_check_only:
        for sp, chunks in split_buckets.items():
            if not chunks:
                manifest["splits"][sp] = {"num_sequences": 0, "wind_drop_sequences": 0}
                continue
            merged = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}
            sp_path = split_dir / f"{sp}.npz"
            _atomic_save_npz(sp_path, **merged)
            n_seq = int(merged["static_ctx"].shape[0])
            n_wd = int(np.sum(merged["is_wind_drop"] > 0))
            manifest["splits"][sp] = {"num_sequences": n_seq, "wind_drop_sequences": n_wd, "path": str(sp_path)}
            print(f"[split] {sp}: {n_seq} sequences ({n_wd} wind-drop surfacing)")

    manifest_path = out_root / "dataset_manifest.json"
    _atomic_save_json(manifest_path, manifest)
    audit_png = out_root / "real_hab_dataset_audit.png"
    _save_audit_plot(manifest, audit_png)
    print(f"\nManifest: {manifest_path}")
    print(f"Audit:    {audit_png}")
    return manifest_path


def main() -> None:
    p = argparse.ArgumentParser(description="Build real multi-lake SatHAB dataset via Planetary Computer + Open-Meteo")
    p.add_argument("--out-dir", type=str, default="./sathab_realts_v1")
    p.add_argument("--lakes", type=str, default="taihu,chaohu,erie_west")
    p.add_argument("--years", type=str, default="2019,2020,2021,2022,2023,2024,2025")
    p.add_argument("--season-start", type=str, default="05-01")
    p.add_argument("--season-end", type=str, default="10-31")
    p.add_argument("--source", type=str, choices=["olci", "s2", "hybrid"], default="olci")
    p.add_argument("--seq-len", type=int, default=8)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--erie-nccos-dir", type=str, default="")
    p.add_argument("--sanity-check-only", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--include-extra-bands", action="store_true")
    p.add_argument("--cadence-days", type=int, default=0, help="0=auto (3d for s2, 1d for olci)")
    p.add_argument("--offline-rewindow-only", action="store_true", help="Rebuild splits strictly from existing raw_cache")
    args = p.parse_args()

    lakes = [x.strip() for x in args.lakes.split(",") if x.strip()]
    years = [int(x.strip()) for x in args.years.split(",") if x.strip()]
    build_real_hab_dataset(
        out_dir=args.out_dir,
        lakes=lakes,
        years=years,
        season_mmdd=(args.season_start, args.season_end),
        source=args.source,
        seq_len=args.seq_len,
        stride=args.stride,
        erie_nccos_dir=args.erie_nccos_dir or None,
        sanity_check_only=args.sanity_check_only,
        resume=not args.no_resume,
        workers=args.workers,
        include_extra_bands=args.include_extra_bands,
        cadence_days=args.cadence_days,
        offline_rewindow_only=args.offline_rewindow_only,
    )


if __name__ == "__main__":
    main()
