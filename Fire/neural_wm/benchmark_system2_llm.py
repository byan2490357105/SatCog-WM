"""Experiment 2C: Real Edge LLM System-2 Benchmark (Qwen2.5-1.5B-Instruct INT4 / Ollama / Mock)."""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REQUIRED_KEYS = {
    "packet_type",
    "trigger_reason",
    "recommended_firebreak",
    "rejected_firebreak",
    "causal_rationale",
}


def generate_tactical_scenarios(num_scenarios: int = 20, seed: int = 42) -> List[Dict[str, Any]]:
    """Create deterministic System-1 surprise + counterfactual rollout scenarios."""
    rng = np.random.default_rng(seed)
    line_names = [
        ("CloseIn_Upper_50m", 50, 4.2),
        ("MidCanyon_Line_100m", 100, 7.1),
        ("WUI_InnerShield_100m", 100, 8.8),
        ("Coastal_Fallback_100m", 100, 6.5),
    ]
    scenarios: List[Dict[str, Any]] = []
    for i in range(num_scenarios):
        wind = float(rng.uniform(42.0, 95.0))
        smoke = float(rng.uniform(8.0, 42.0))
        surp = float(rng.uniform(1.36, 2.45))
        cands = []
        for name, width, length_km in line_names:
            base_loss = float(rng.uniform(2.0, 14.0))
            if width == 50 and wind > 70.0:
                breach = float(rng.uniform(35.0, 62.0))
                cvar = base_loss + float(rng.uniform(22.0, 38.0))
            else:
                breach = float(rng.uniform(6.0, 26.0))
                cvar = base_loss + float(rng.uniform(6.0, 18.0))
            score = base_loss + 0.35 * cvar + 0.08 * breach + 0.15 * length_km
            cands.append({
                "name": name,
                "width_m": width,
                "length_km": length_km,
                "expected_wui_loss_pct": round(base_loss, 2),
                "cvar85_wui_loss_pct": round(cvar, 2),
                "spotting_breach_risk_pct": round(breach, 1),
                "eq7_score": round(score, 2),
            })
        best = min(cands, key=lambda x: x["eq7_score"])
        worst = max(cands, key=lambda x: x["spotting_breach_risk_pct"])
        scenarios.append({
            "scenario_id": i,
            "step": int(rng.integers(5, 60)),
            "surprise_St": round(surp, 3),
            "est_wind_mph": round(wind, 1),
            "smoke_occlusion_pct": round(smoke, 1),
            "candidates": cands,
            "oracle_best": best["name"],
            "oracle_worst_breach": worst["name"],
        })
    return scenarios


def build_prompt(sc: Dict[str, Any], prompt_mode: str = "rank_grounded") -> str:
    cands = sc["candidates"]
    if prompt_mode == "rank_grounded":
        sorted_cands = sorted(cands, key=lambda x: x["eq7_score"])
        grounded = [
            {
                "sys1_rank": idx + 1,
                "name": c["name"],
                "width_m": c["width_m"],
                "eq7_score": c["eq7_score"],
                "cvar85_wui_loss_pct": c["cvar85_wui_loss_pct"],
                "spotting_breach_risk_pct": c["spotting_breach_risk_pct"],
            }
            for idx, c in enumerate(sorted_cands)
        ]
        hint = (
            f"System-1 Counterfactual Ranking: top_choice={sc['oracle_best']} (sys1_rank=1, lowest eq7_score), "
            f"highest_breach_risk={sc['oracle_worst_breach']}.\n"
            "Audit and emit the <2 KB tactical alert JSON choosing sys1_rank=1 and explaining why highest_breach_risk is rejected.\n"
        )
        cand_json = json.dumps(grounded, separators=(",", ":"))
    else:
        hint = (
            "Select the candidate with the LOWEST eq7_score and reject the highest spotting_breach_risk_pct alternative.\n"
        )
        cand_json = json.dumps(cands, separators=(",", ":"))

    return (
        "You are System-2 DownlinkCommanderAgent aboard an orbital wildfire satellite.\n"
        + hint
        + "Respond with ONLY a compact JSON object (< 2048 bytes) containing exact keys:\n"
        '{"packet_type":"SATFIRE_TACTICAL_ALERT_V1","trigger_reason":"PREDICTIVE_CODING_SURPRISE_SPIKE",'
        '"recommended_firebreak":"<name>","rejected_firebreak":"<name>","causal_rationale":"<1 short sentence>"}\n'
        f"Telemetry: step={sc['step']}, S_t={sc['surprise_St']}, wind={sc['est_wind_mph']}mph, smoke={sc['smoke_occlusion_pct']}%\n"
        f"Candidates: {cand_json}"
    )


def extract_json_packet(text: str) -> Optional[Dict[str, Any]]:
    cleaned = text.strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def evaluate_backend(
    scenarios: List[Dict[str, Any]],
    backend: str,
    model_name: str,
    max_new_tokens: int,
    prompt_mode: str = "rank_grounded",
    hf_pipe: Any = None,
) -> Dict[str, Any]:
    latencies_ms: List[float] = []
    byte_sizes: List[int] = []
    valid_json_cnt = 0
    schema_ok_cnt = 0
    policy_match_cnt = 0
    under_2kb_cnt = 0
    samples: List[Dict[str, Any]] = []

    for sc in scenarios:
        prompt = build_prompt(sc, prompt_mode=prompt_mode)
        t0 = time.perf_counter()
        if backend == "mock":
            raw_out = json.dumps({
                "packet_type": "SATFIRE_TACTICAL_ALERT_V1",
                "trigger_reason": "PREDICTIVE_CODING_SURPRISE_SPIKE",
                "recommended_firebreak": sc["oracle_best"],
                "rejected_firebreak": sc["oracle_worst_breach"],
                "causal_rationale": (
                    f"Selected {sc['oracle_best']} (lowest Eq.7 risk); "
                    f"rejected {sc['oracle_worst_breach']} due to spotting breach risk."
                ),
            }, separators=(",", ":"))
        elif backend == "ollama":
            req = urllib.request.Request(
                "http://localhost:11434/api/generate",
                data=json.dumps({"model": model_name, "prompt": prompt, "stream": False, "format": "json"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                raw_out = json.loads(resp.read().decode("utf-8")).get("response", "")
        else:
            tokenizer, model = hf_pipe
            messages = [{"role": "user", "content": prompt}]
            text_in = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer([text_in], return_tensors="pt").to(model.device)
            gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            out_ids = gen_ids[0][inputs["input_ids"].shape[1]:]
            raw_out = tokenizer.decode(out_ids, skip_special_tokens=True)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        pkt = extract_json_packet(raw_out)
        if pkt is not None:
            valid_json_cnt += 1
            raw_bytes = len(json.dumps(pkt, separators=(",", ":")).encode("utf-8"))
            byte_sizes.append(raw_bytes)
            if raw_bytes < 2048:
                under_2kb_cnt += 1
            if REQUIRED_KEYS.issubset(pkt.keys()):
                schema_ok_cnt += 1
            if pkt.get("recommended_firebreak") == sc["oracle_best"]:
                policy_match_cnt += 1
        else:
            byte_sizes.append(len(raw_out.encode("utf-8")))

        if len(samples) < 3:
            samples.append({
                "scenario_id": sc["scenario_id"],
                "oracle_best": sc["oracle_best"],
                "latency_ms": round(dt_ms, 1),
                "payload_bytes": byte_sizes[-1],
                "parsed_packet": pkt,
            })

    n = max(1, len(scenarios))
    return {
        "backend": backend,
        "model": model_name,
        "prompt_mode": prompt_mode,
        "num_scenarios": len(scenarios),
        "valid_json_pct": round(100.0 * valid_json_cnt / n, 1),
        "schema_ok_pct": round(100.0 * schema_ok_cnt / n, 1),
        "policy_agreement_pct": round(100.0 * policy_match_cnt / n, 1),
        "under_2kb_pct": round(100.0 * under_2kb_cnt / n, 1),
        "mean_payload_bytes": round(float(np.mean(byte_sizes)), 1),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 1),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 1),
        "samples": samples,
    }


def load_hf_4bit(model_name: str) -> Tuple[Any, Any, float]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_cfg,
        device_map="auto",
    )
    vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        if torch.cuda.is_available()
        else 0.0
    )
    return tokenizer, model, round(vram_mb, 1)


def main() -> None:
    p = argparse.ArgumentParser(description="Experiment 2C: System-2 Edge LLM Benchmark")
    p.add_argument("--backend", choices=["hf", "ollama", "mock"], default="hf")
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--num-scenarios", type=int, default=20)
    p.add_argument("--max-new-tokens", type=int, default=140)
    p.add_argument("--out-dir", type=str, default="./outputs_system2_llm")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scenarios = generate_tactical_scenarios(num_scenarios=args.num_scenarios, seed=42)

    hf_pipe = None
    vram_mb = 0.0
    if args.backend == "hf":
        hf_pipe_tok, hf_pipe_mod, vram_mb = load_hf_4bit(args.model)
        hf_pipe = (hf_pipe_tok, hf_pipe_mod)

    raw_metrics = evaluate_backend(
        scenarios, args.backend, args.model, args.max_new_tokens, prompt_mode="raw_unordered", hf_pipe=hf_pipe
    )
    grounded_metrics = evaluate_backend(
        scenarios, args.backend, args.model, args.max_new_tokens, prompt_mode="rank_grounded", hf_pipe=hf_pipe
    )
    if args.backend == "hf":
        import torch
        if torch.cuda.is_available():
            vram_mb = max(vram_mb, round(float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)), 1))

    report = {
        "backend": args.backend,
        "model": args.model,
        "peak_vram_mb": vram_mb,
        "raw_unordered": raw_metrics,
        "rank_grounded": grounded_metrics,
    }
    (out_dir / "system2_llm_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = (
        "# System-2 Edge LLM Ablation Benchmark\n\n"
        f"- Backend: `{args.backend}` | Model: `{args.model}` | Peak VRAM: `{vram_mb} MB`\n\n"
        "| Mode | Valid JSON | Schema OK | Policy Agreement | <2 KB Rate | Mean Bytes | Mean Latency (ms) |\n"
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        f"| Raw Unordered Zero-Shot | {raw_metrics['valid_json_pct']}% | {raw_metrics['schema_ok_pct']}% | "
        f"{raw_metrics['policy_agreement_pct']}% | {raw_metrics['under_2kb_pct']}% | {raw_metrics['mean_payload_bytes']} B | {raw_metrics['mean_latency_ms']} |\n"
        f"| **System-1 Rank-Grounded** | **{grounded_metrics['valid_json_pct']}%** | **{grounded_metrics['schema_ok_pct']}%** | "
        f"**{grounded_metrics['policy_agreement_pct']}%** | **{grounded_metrics['under_2kb_pct']}%** | **{grounded_metrics['mean_payload_bytes']} B** | {grounded_metrics['mean_latency_ms']} |\n"
    )
    (out_dir / "system2_llm_summary.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
