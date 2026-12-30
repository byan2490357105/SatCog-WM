"""Live Edge ONNX Hardware Profiler & Orbital SWaP-C Ledger for SatHAB-WM."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import numpy as np
import onnxruntime as ort
import psutil


def _make_dummy_feed(sess: ort.InferenceSession) -> Dict[str, np.ndarray]:
    feed: Dict[str, np.ndarray] = {}
    for inp in sess.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
        arr = np.zeros(shape, dtype=np.float32)
        if inp.name == "met_vec":
            arr[..., :] = np.array([0.25, 0.18, 0.15, 0.72, 0.60, 0.45, 0.20][: shape[-1]], dtype=np.float32)
        elif inp.name == "has_prior":
            arr[...] = 1.0
        elif inp.name == "logvar_prior_prev":
            arr[...] = -2.0
        elif inp.name == "obs_wst":
            arr[...] = 0.65
        elif inp.name == "obs_fai":
            arr[...] = 0.20
        feed[inp.name] = arr
    return feed


def _profile_onnx(onnx_path: Path, threads: int, warmup: int, iters: int) -> Dict[str, Any]:
    proc = psutil.Process(os.getpid())
    rss_before = proc.memory_info().rss

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    feed = _make_dummy_feed(sess)

    for _ in range(max(1, warmup)):
        sess.run(None, feed)

    rss_delta_mb = max(0.0, (proc.memory_info().rss - rss_before) / (1024.0 * 1024.0))
    lat_ms: List[float] = []
    for _ in range(max(1, iters)):
        t0 = time.perf_counter()
        sess.run(None, feed)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(lat_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "model_name": onnx_path.name,
        "threads": threads,
        "size_mb": round(onnx_path.stat().st_size / (1024.0 * 1024.0), 3),
        "rss_delta_mb": round(rss_delta_mb, 2),
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "fps": round(1000.0 / max(1e-6, mean_ms), 1),
        "rollout_5cand_8step_ms": round(40.0 * mean_ms, 1),
    }


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> None:
    p = argparse.ArgumentParser(description="SatHAB-WM Live Edge ONNX Profiler & SWaP-C Ledger")
    p.add_argument("--fp32-onnx", type=str, default="")
    p.add_argument("--int8-onnx", type=str, required=True)
    p.add_argument("--results-dir", type=str, default="")
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--warmup", type=int, default=15)
    p.add_argument("--out-dir", type=str, default="./outputs_edge_profile")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    int8_path = Path(args.int8_onnx)
    fp32_path = Path(args.fp32_onnx) if args.fp32_onnx and Path(args.fp32_onnx).exists() else None

    profiles: List[Dict[str, Any]] = []
    if fp32_path is not None:
        profiles.append({"precision": "FP32", **_profile_onnx(fp32_path, 1, args.warmup, args.iters)})
        profiles.append({"precision": "FP32", **_profile_onnx(fp32_path, 4, args.warmup, args.iters)})
    if int8_path.exists():
        profiles.append({"precision": "INT8", **_profile_onnx(int8_path, 1, args.warmup, args.iters)})
        profiles.append({"precision": "INT8", **_profile_onnx(int8_path, 4, args.warmup, args.iters)})
    else:
        print(f"[warn] INT8 ONNX not found at {int8_path}; profiling FP32 only.")

    root = Path(args.results_dir) if args.results_dir else None
    real_rep = _load_json(root / "outputs_real_hab" / "real_hab_benchmark_report.json") if root else None
    causal_rep = _load_json(root / "outputs_active_causal" / "active_causal_report.json") if root else None
    qlora_rep = _load_json(root / "outputs_system2_qlora" / "qlora_system2_report.json") if root else None

    ledger = {
        "profiles": profiles,
        "has_real_benchmark": real_rep is not None,
        "has_active_causal": causal_rep is not None,
        "has_system2_qlora": qlora_rep is not None,
    }
    (out_dir / "edge_deployment_profile.json").write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    lines = [
        "# SatHAB-WM Edge ONNX SWaP-C Profile",
        "",
        "| Precision | Threads | Size (MB) | P50 (ms) | P95 (ms) | FPS | 5-Cand x 8-Step (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in profiles:
        lines.append(
            f"| {r['precision']} | {r['threads']} | {r['size_mb']:.3f} | {r['p50_ms']:.2f} | "
            f"{r['p95_ms']:.2f} | {r['fps']:.1f} | {r['rollout_5cand_8step_ms']:.1f} |"
        )
    (out_dir / "edge_deployment_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    tex_lines = [
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Precision & Threads & Size (MB) & P50 (ms) & P95 (ms) & FPS & 5-Cand $\times$ 8-Step (ms) \\",
        r"\midrule",
    ]
    for r in profiles:
        tex_lines.append(
            f"{r['precision']} & {r['threads']} & {r['size_mb']:.3f} & {r['p50_ms']:.2f} & "
            f"{r['p95_ms']:.2f} & {r['fps']:.1f} & {r['rollout_5cand_8step_ms']:.1f} \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (out_dir / "edge_deployment_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print(f"Saved edge profile -> {out_dir / 'edge_deployment_profile.json'}")


if __name__ == "__main__":
    main()
