"""Export SatFireJEPAWorldModel single-step inference to FP32/INT8 ONNX and benchmark latency."""

from __future__ import annotations

import argparse
import inspect
import os
import time
import numpy as np
import onnxruntime as ort
import torch

from model import OnnxStepWrapper, SatFireJEPAWorldModel


def main() -> None:
    p = argparse.ArgumentParser(description="Export & benchmark SatFireJEPAWorldModel ONNX")
    p.add_argument("--ckpt", type=str, default="", help="Path to best_satfire_wm.pt")
    p.add_argument("--dummy-weights", action="store_true", help="Export with random weights for SWaP profiling")
    p.add_argument("--out-dir", type=str, default="./onnx_exports")
    p.add_argument("--iters", type=int, default=50)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    wm = SatFireJEPAWorldModel(static_ch=5, latent_ch=64, hidden_ch=96)
    if args.ckpt and os.path.exists(args.ckpt):
        state = torch.load(args.ckpt, map_location="cpu")
        wm.load_state_dict(state["model"])
    elif not args.dummy_weights:
        print("Warning: no --ckpt provided; exporting initialized weights for profiling.")
    wm.eval()

    wrapper = OnnxStepWrapper(wm).eval()
    h_prev = torch.zeros(1, 96, 16, 16)
    mu_p = torch.zeros(1, 64, 16, 16)
    lv_p = torch.zeros(1, 64, 16, 16)
    static_ctx = torch.randn(1, 5, 64, 64)
    goes_obs = torch.rand(1, 1, 8, 8)
    smoke_mask = torch.zeros(1, 1, 8, 8)
    action_eff = torch.zeros(1, 2, 64, 64)
    wind_vec = torch.tensor([[0.85, 0.72, -0.69, 0.65, 0.25, 0.0, 0.70]], dtype=torch.float32)
    has_prior = torch.tensor([1.0], dtype=torch.float32)
    burn_logit_prev = torch.full((1, 1, 64, 64), -6.0, dtype=torch.float32)
    h32_prev = torch.zeros(1, wm.h32_ch, 32, 32, dtype=torch.float32)

    fp32_path = os.path.join(args.out_dir, "satfire_wm_fp32.onnx")
    export_kwargs = {
        "input_names": ["h_prev", "mu_prior_prev", "logvar_prior_prev", "static_ctx", "goes_obs", "smoke_mask", "action_eff", "wind_vec", "has_prior", "burn_logit_prev", "h32_prev"],
        "output_names": ["h_next", "mu_prior_next", "logvar_prior_next", "active_prob", "burned_prob", "goes_pred", "surprise", "burn_logit_next", "h32_next"],
        "opset_version": 17,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(
        wrapper,
        (h_prev, mu_p, lv_p, static_ctx, goes_obs, smoke_mask, action_eff, wind_vec, has_prior, burn_logit_prev, h32_prev),
        fp32_path,
        **export_kwargs,
    )
    fp32_mb = os.path.getsize(fp32_path) / (1024.0 * 1024.0)
    print(f"Exported FP32 ONNX: {fp32_path} ({fp32_mb:.2f} MB | Params: {wm.count_parameters():,})")

    int8_path = os.path.join(args.out_dir, "satfire_wm_int8.onnx")
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QUInt8)
        int8_mb = os.path.getsize(int8_path) / (1024.0 * 1024.0)
        print(f"Quantized INT8 ONNX: {int8_path} ({int8_mb:.2f} MB)")
        bench_path = int8_path
    except Exception as exc:
        print(f"INT8 quantization skipped ({exc}); benchmarking FP32 ONNX.")
        bench_path = fp32_path

    sess = ort.InferenceSession(bench_path, providers=["CPUExecutionProvider"])
    feed = {
        "h_prev": h_prev.numpy(),
        "mu_prior_prev": mu_p.numpy(),
        "logvar_prior_prev": lv_p.numpy(),
        "static_ctx": static_ctx.numpy(),
        "goes_obs": goes_obs.numpy(),
        "smoke_mask": smoke_mask.numpy(),
        "action_eff": action_eff.numpy(),
        "wind_vec": wind_vec.numpy(),
        "has_prior": has_prior.numpy(),
        "burn_logit_prev": burn_logit_prev.numpy(),
        "h32_prev": h32_prev.numpy(),
    }
    for _ in range(5):
        sess.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(args.iters):
        sess.run(None, feed)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / args.iters
    print(f"ONNX Runtime CPU Latency: {avg_ms:.2f} ms/frame ({1000.0 / avg_ms:.1f} FPS)")


if __name__ == "__main__":
    main()
