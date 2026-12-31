"""NOAA GLERL / NCEI Western Lake Erie In-Situ HAB Buoy & Grab-Sample Ingestor.

Provides real-world subsurface/near-surface validation ground truth (Phycocyanin, Chlorophyll-a,
Particulate Microcystin) for:
  1. Verifying SatHAB-WM hidden subsurface biomass B_sub during windy/cloudy satellite blindness.
  2. Evaluating real-world sparse point-to-field assimilation across fixed stations (WE2, WE4, WE6, WE8, etc.).

Supports:
  - Direct ingestion of local NOAA CSVs (`--local-csv-dir`),
  - Automatic HTTP discovery from NOAA NCEI Accession archives (DOI: 10.25921/11da-3x54),
  - Built-in `--self-test` mode generating a temporary synthetic NOAA-schema CSV for zero-network verification.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin
import zipfile

import numpy as np

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None

from build_real_hab_dataset import GRID_SIZE, LAKE_CONFIGS, make_canonical_grid

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; SatHAB-WM-Research/1.0; +https://github.com/byan2490357105/SatCog-WM)"
}

# Public NOAA NCEI Accession URLs for GLERL/CIGLR Western Lake Erie HAB Monitoring (DOI: 10.25921/11da-3x54)
NCEI_DIRECT_DATA_URLS = [
    "https://www.ncei.noaa.gov/data/oceans/archive/arc0152/0209116/1.1/data/0-data/",  # 2019 GLERL/CIGLR
    "https://www.ncei.noaa.gov/data/oceans/archive/arc0204/0254720/1.1/data/0-data/",  # 2020-2021 GLERL/CIGLR
    "https://www.ncei.noaa.gov/data/oceans/archive/arc0135/0187718/2.2/data/0-data/",  # 2012-2018 GLERL/CIGLR
]
NCEI_METADATA_XML_URLS = [
    "https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.nodc:0276941&view=xml",  # 2013-2024 Lake Erie
    "https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.nodc:GLERL-CIGLR-HAB-LakeErie-water-qual&view=xml",
]
NCEI_ARCHIVE_PREFIX = "https://www.ncei.noaa.gov/data/oceans/archive/"
NCEI_ACCESSION_URLS = NCEI_DIRECT_DATA_URLS + NCEI_METADATA_XML_URLS


def _parse_float(val: Any) -> float:
    if val is None:
        return float("nan")
    s = str(val).strip()
    if not s or s.lower() in {"na", "nan", "nd", "bdl", "null", "none", "-999", "-9999"}:
        return float("nan")
    s = s.lstrip("<>").strip()
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _parse_date(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip().split(" ")[0].split("T")[0]
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d", "%m-%d-%Y", "%Y%m%d", "%d-%b-%Y", "%d-%b-%y"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def _find_col(headers: List[str], patterns: List[str]) -> Optional[str]:
    norm = {h: re.sub(r"[^a-z0-9]+", "_", h.lower()).strip("_") for h in headers}
    toks_map = {h: set(nh.split("_")) for h, nh in norm.items()}
    for pat in patterns:
        for h, nh in norm.items():
            if nh == pat or pat in toks_map[h] or nh.startswith(pat + "_") or nh.endswith("_" + pat):
                return h
    for pat in patterns:
        if len(pat) >= 4:
            for h, nh in norm.items():
                if pat in nh:
                    return h
    return None


def _discover_ncei_csv_links(timeout: int = 12, max_depth: int = 4, max_pages: int = 60) -> List[str]:
    if requests is None:
        return []
    csv_links: List[str] = []
    zip_links: List[str] = []
    visited: set = set()
    queue: List[Tuple[str, str, int]] = (
        [(u, u, 0) for u in NCEI_DIRECT_DATA_URLS]
        + [(u, NCEI_ARCHIVE_PREFIX, 0) for u in NCEI_METADATA_XML_URLS]
    )
    pages_fetched = 0
    status_counts: Dict[int, int] = {}
    net_errors = 0
    skip_segs = {"about", "metadata", "supplemental", "0-metadata", "1-metadata"}

    while queue and pages_fetched < max_pages:
        cur_url, root_url, depth = queue.pop(0)
        if cur_url in visited:
            continue
        visited.add(cur_url)
        pages_fetched += 1
        try:
            r = requests.get(cur_url, timeout=timeout, headers=HTTP_HEADERS)
            status_counts[r.status_code] = status_counts.get(r.status_code, 0) + 1
            if r.status_code != 200:
                continue
            is_xml = ("view=xml" in cur_url) or r.text.lstrip().startswith("<?xml")
            if is_xml:
                raw_urls = re.findall(r'https?://www\.ncei\.noaa\.gov/data/oceans/archive/[^\s<>"\']+', r.text)
                for u in raw_urls:
                    clean_u = u.split("#")[0].split("?")[0]
                    low_u = clean_u.lower()
                    if low_u.endswith(".csv"):
                        if clean_u not in csv_links:
                            csv_links.append(clean_u)
                    elif low_u.endswith(".zip"):
                        if clean_u not in zip_links:
                            zip_links.append(clean_u)
                    else:
                        segs = {s.lower() for s in clean_u.strip("/").split("/") if s}
                        if segs & skip_segs:
                            continue
                        dir_u = clean_u if clean_u.endswith("/") else clean_u + "/"
                        if dir_u not in visited and depth < max_depth:
                            queue.append((dir_u, dir_u, depth + 1))
                continue

            base = r.url if (r.url.endswith("/") or "/archive/accession/" in r.url) else r.url + "/"
            for href in re.findall(r'href=["\']([^"\']+)["\']', r.text, flags=re.IGNORECASE):
                if (
                    not href
                    or href.startswith(("?", "#", "mailto:", "javascript:", "../"))
                    or href in {"..", "../"}
                ):
                    continue
                full_url = urljoin(base, href).split("#")[0].split("?")[0]
                low_url = full_url.lower()
                if low_url.endswith(".csv"):
                    if full_url.startswith(NCEI_ARCHIVE_PREFIX) or full_url.startswith(root_url):
                        if full_url not in csv_links:
                            csv_links.append(full_url)
                elif low_url.endswith(".zip"):
                    if full_url.startswith(NCEI_ARCHIVE_PREFIX) or full_url.startswith(root_url):
                        if full_url not in zip_links:
                            zip_links.append(full_url)
                elif depth < max_depth and full_url not in visited and full_url.startswith(NCEI_ARCHIVE_PREFIX):
                    segs = {s.lower() for s in full_url.strip("/").split("/") if s}
                    if segs & skip_segs:
                        continue
                    is_dir = href.endswith("/") or full_url.rstrip("/").endswith("0-data")
                    if not is_dir:
                        continue
                    dir_url = full_url if full_url.endswith("/") else full_url + "/"
                    if dir_url in visited:
                        continue
                    if cur_url.startswith(NCEI_ARCHIVE_PREFIX):
                        if dir_url.startswith(root_url) and len(dir_url.rstrip("/")) > len(cur_url.rstrip("/")):
                            queue.append((dir_url, root_url, depth + 1))
                    else:
                        # Discovered from /archive/accession/<id> landing page
                        queue.append((dir_url, dir_url, depth + 1))
        except Exception:
            net_errors += 1
            continue

    print(
        f"[noaa] probed {pages_fetched} NCEI page(s) -> found {len(csv_links)} csv, {len(zip_links)} zip "
        f"(statuses={status_counts}, errors={net_errors})"
    )
    return csv_links + zip_links


def parse_noaa_erie_csvs(csv_paths: List[Path]) -> Dict[str, Any]:
    """Parse one or more NOAA GLERL Lake Erie CSVs into canonical daily gridded probe tensors."""
    cfg = LAKE_CONFIGS["erie_west"]
    dst_lat, dst_lon = make_canonical_grid(cfg, GRID_SIZE)
    min_lon, min_lat, max_lon, max_lat = cfg.bbox

    records: List[Dict[str, Any]] = []
    for p in csv_paths:
        with open(p, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                continue
            hdr = list(reader.fieldnames)
            c_date = _find_col(hdr, ["date", "sample_date", "utc_date"])
            c_sta = _find_col(hdr, ["station", "site"])
            c_lat = _find_col(hdr, ["latitude", "lat_deg", "lat_dd", "lat"])
            c_lon = _find_col(hdr, ["longitude", "lon_deg", "long_deg", "lon_dd", "lon", "long"])
            c_phy = _find_col(hdr, ["phycocyanin", "extracted_pc", "pc_ug"])
            c_chl = _find_col(hdr, ["chlorophyll", "extracted_chl", "chl_a", "chla"])
            c_mc = _find_col(hdr, ["particulate_microcystin", "total_microcystin", "microcystin", "particulate_mc", "mc_ug"])
            c_temp = _find_col(hdr, ["temp"])
            if not all([c_date, c_lat, c_lon]) or not any([c_phy, c_chl, c_mc]):
                continue

            for row in reader:
                d_str = _parse_date(row.get(c_date))
                lat = _parse_float(row.get(c_lat))
                lon = _parse_float(row.get(c_lon))
                if d_str is None or not np.isfinite(lat) or not np.isfinite(lon):
                    continue
                if lon > 0:
                    lon = -lon  # guard missing minus sign on western hemisphere lon
                if not (min_lat - 0.1 <= lat <= max_lat + 0.1 and min_lon - 0.1 <= lon <= max_lon + 0.1):
                    continue
                phy = _parse_float(row.get(c_phy)) if c_phy else float("nan")
                chl = _parse_float(row.get(c_chl)) if c_chl else float("nan")
                mc = _parse_float(row.get(c_mc)) if c_mc else float("nan")
                if not any(np.isfinite(x) for x in (phy, chl, mc)):
                    continue
                records.append(
                    {
                        "date": d_str,
                        "station": str(row.get(c_sta, "UNK")).strip() if c_sta else "UNK",
                        "lat": lat,
                        "lon": lon,
                        "phycocyanin": phy,
                        "chlorophyll_a": chl,
                        "microcystin": mc,
                        "temp_c": _parse_float(row.get(c_temp)) if c_temp else float("nan"),
                    }
                )

    if not records:
        raise RuntimeError("No valid Western Lake Erie station records parsed from supplied CSVs.")

    dates = sorted({r["date"] for r in records})
    d_to_i = {d: i for i, d in enumerate(dates)}
    n_d = len(dates)

    probe_phy = np.zeros((n_d, 1, GRID_SIZE, GRID_SIZE), dtype=np.float32)
    probe_chl = np.zeros((n_d, 1, GRID_SIZE, GRID_SIZE), dtype=np.float32)
    probe_mc = np.zeros((n_d, 1, GRID_SIZE, GRID_SIZE), dtype=np.float32)
    probe_mask = np.zeros((n_d, 1, GRID_SIZE, GRID_SIZE), dtype=np.float32)
    cnt_phy = np.zeros((n_d, GRID_SIZE, GRID_SIZE), dtype=np.float32)
    cnt_chl = np.zeros((n_d, GRID_SIZE, GRID_SIZE), dtype=np.float32)
    cnt_mc = np.zeros((n_d, GRID_SIZE, GRID_SIZE), dtype=np.float32)

    # Normalize biological concentrations robustly using 95th percentile (fallback physical caps)
    phy_vals = np.array([r["phycocyanin"] for r in records if np.isfinite(r["phycocyanin"])], dtype=np.float64)
    chl_vals = np.array([r["chlorophyll_a"] for r in records if np.isfinite(r["chlorophyll_a"])], dtype=np.float64)
    mc_vals = np.array([r["microcystin"] for r in records if np.isfinite(r["microcystin"])], dtype=np.float64)

    phy_scale = float(np.percentile(phy_vals, 95)) if phy_vals.size >= 5 else 25.0
    chl_scale = float(np.percentile(chl_vals, 95)) if chl_vals.size >= 5 else 60.0
    mc_scale = float(np.percentile(mc_vals, 95)) if mc_vals.size >= 5 else 10.0
    phy_scale = max(5.0, phy_scale)
    chl_scale = max(10.0, chl_scale)
    mc_scale = max(2.0, mc_scale)

    lat_vec = dst_lat[:, 0]
    lon_vec = dst_lon[0, :]
    station_set = sorted({r["station"] for r in records})

    for r in records:
        di = d_to_i[r["date"]]
        ri = int(np.argmin(np.abs(lat_vec - r["lat"])))
        ci = int(np.argmin(np.abs(lon_vec - r["lon"])))
        probe_mask[di, 0, ri, ci] = 1.0
        if np.isfinite(r["phycocyanin"]):
            probe_phy[di, 0, ri, ci] += float(np.clip(r["phycocyanin"] / phy_scale, 0.0, 1.0))
            cnt_phy[di, ri, ci] += 1.0
        if np.isfinite(r["chlorophyll_a"]):
            probe_chl[di, 0, ri, ci] += float(np.clip(r["chlorophyll_a"] / chl_scale, 0.0, 1.0))
            cnt_chl[di, ri, ci] += 1.0
        if np.isfinite(r["microcystin"]):
            probe_mc[di, 0, ri, ci] += float(np.clip(r["microcystin"] / mc_scale, 0.0, 1.0))
            cnt_mc[di, ri, ci] += 1.0

    nz_phy = cnt_phy > 0
    nz_chl = cnt_chl > 0
    nz_mc = cnt_mc > 0
    probe_phy[:, 0][nz_phy] /= cnt_phy[nz_phy]
    probe_chl[:, 0][nz_chl] /= cnt_chl[nz_chl]
    probe_mc[:, 0][nz_mc] /= cnt_mc[nz_mc]

    # Unified cyano subsurface proxy: prefer phycocyanin, fallback to chlorophyll-a, then microcystin
    probe_vals = np.where(
        cnt_phy[:, None, :, :] > 0,
        probe_phy,
        np.where(cnt_chl[:, None, :, :] > 0, probe_chl, probe_mc),
    ).astype(np.float32)

    return {
        "dates": np.array(dates),
        "probe_vals": probe_vals,
        "probe_phy": probe_phy,
        "probe_chl": probe_chl,
        "probe_mc": probe_mc,
        "probe_mask": probe_mask,
        "num_records": len(records),
        "stations": station_set,
        "scales": {"phycocyanin": phy_scale, "chlorophyll_a": chl_scale, "microcystin": mc_scale},
    }


def ingest_noaa_erie_buoys(
    out_dir: str,
    local_csv_dir: Optional[str] = None,
    erie_raw_cache_dir: Optional[str] = None,
) -> Path:
    """Ingest NOAA GLERL Lake Erie CSVs and align with satellite cache dates when available."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    csv_paths: List[Path] = []
    tmp_dl: Optional[Path] = None

    try:
        if local_csv_dir and Path(local_csv_dir).is_dir():
            csv_paths = sorted(Path(local_csv_dir).rglob("*.csv"))
        else:
            links = _discover_ncei_csv_links()
            if links and requests is not None:
                tmp_dl = Path(tempfile.mkdtemp(prefix="noaa_erie_"))
                for idx, url in enumerate(links[:24]):
                    try:
                        r = requests.get(url, timeout=60, headers=HTTP_HEADERS)
                        if r.status_code != 200 or len(r.content) <= 256:
                            continue
                        if url.lower().endswith(".zip"):
                            zp = tmp_dl / f"ncei_{idx}.zip"
                            zp.write_bytes(r.content)
                            try:
                                with zipfile.ZipFile(zp, "r") as zf:
                                    for mi, member in enumerate(zf.infolist()):
                                        if member.is_dir() or not member.filename.lower().endswith(".csv"):
                                            continue
                                        out_csv = tmp_dl / f"ncei_{idx}_{mi}.csv"
                                        out_csv.write_bytes(zf.read(member))
                                        csv_paths.append(out_csv)
                            except zipfile.BadZipFile:
                                continue
                        else:
                            p = tmp_dl / f"ncei_{idx}.csv"
                            p.write_bytes(r.content)
                            csv_paths.append(p)
                    except Exception:
                        continue

        if not csv_paths:
            raise RuntimeError(
                "No NOAA Erie CSVs found locally or via NCEI HTTP discovery. "
                "Supply --local-csv-dir downloaded from https://doi.org/10.25921/11da-3x54"
            )

        parsed = parse_noaa_erie_csvs(csv_paths)
        aligned_info: Dict[str, Any] = {"matched_satellite_days": 0}

        # Align onto erie_west_YYYY.npz date stacks if raw_cache exists
        if erie_raw_cache_dir and Path(erie_raw_cache_dir).is_dir():
            buoy_date_idx = {str(d): i for i, d in enumerate(parsed["dates"])}
            matched_days = 0
            for npz_p in sorted(Path(erie_raw_cache_dir).glob("erie_west_*.npz")):
                d = np.load(npz_p, allow_pickle=False)
                sat_dates = [str(x) for x in d["dates"]]
                for sd in sat_dates:
                    if sd in buoy_date_idx:
                        matched_days += 1
            aligned_info["matched_satellite_days"] = matched_days

        out_npz = out_root / "noaa_erie_insitu_aligned.npz"
        np.savez_compressed(
            out_npz,
            dates=parsed["dates"],
            probe_vals=parsed["probe_vals"],
            probe_phy=parsed["probe_phy"],
            probe_chl=parsed["probe_chl"],
            probe_mc=parsed["probe_mc"],
            probe_mask=parsed["probe_mask"],
        )
        audit = {
            "source": "NOAA GLERL/CIGLR Western Lake Erie HAB Monitoring (DOI: 10.25921/11da-3x54)",
            "num_records": parsed["num_records"],
            "num_unique_dates": int(len(parsed["dates"])),
            "stations": parsed["stations"],
            "scales_ug_per_L": parsed["scales"],
            **aligned_info,
            "out_npz": str(out_npz),
        }
        (out_root / "noaa_erie_buoy_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print(f"NOAA Erie In-Situ Ingested: {parsed['num_records']} records, {len(parsed['dates'])} dates -> {out_npz}")
        return out_npz
    finally:
        if tmp_dl is not None:
            shutil.rmtree(tmp_dl, ignore_errors=True)


def run_self_test() -> None:
    """Zero-network self-test verifying CSV parsing, grid mapping, and NPZ output."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="noaa_selftest_"))
    try:
        csv_dir = tmp_dir / "csvs"
        out_dir = tmp_dir / "out"
        csv_dir.mkdir(parents=True, exist_ok=True)
        sample_csv = csv_dir / "glerl_hab_sample.csv"
        sample_csv.write_text(
            "Date,Station,Lat_DegN,Lon_DegW,Extracted_Phycocyanin_ug_L,Extracted_Chl_a_ug_L,Particulate_Microcystin_ug_L,Temp_C\n"
            "2023-07-15,WE2,41.762,-83.330,18.4,42.1,3.2,24.5\n"
            "2023-07-15,WE4,41.827,-83.193,9.2,26.0,1.4,24.1\n"
            "2023-07-18,WE6,41.705,-83.385,31.0,68.5,6.8,25.8\n"
            "2023-07-18,WE8,41.834,-83.364,14.5,33.0,2.1,25.2\n",
            encoding="utf-8",
        )
        out_npz = ingest_noaa_erie_buoys(str(out_dir), local_csv_dir=str(csv_dir))
        data = np.load(out_npz, allow_pickle=False)
        assert data["probe_vals"].shape == (2, 1, 64, 64)
        assert int(data["probe_mask"].sum()) == 4
        assert float(data["probe_phy"].max()) > 0.0
        assert float(data["probe_mc"].max()) > 0.0
        print("NOAA Erie Buoy Ingestor --self-test PASSED (4 station records -> (2, 1, 64, 64)).")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Ingest NOAA GLERL Western Lake Erie in-situ HAB station CSVs")
    p.add_argument("--out-dir", type=str, default="./sathab_realts_v1")
    p.add_argument("--local-csv-dir", type=str, default="")
    p.add_argument("--erie-raw-cache-dir", type=str, default="")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return
    ingest_noaa_erie_buoys(
        out_dir=args.out_dir,
        local_csv_dir=args.local_csv_dir or None,
        erie_raw_cache_dir=args.erie_raw_cache_dir or None,
    )


if __name__ == "__main__":
    main()
