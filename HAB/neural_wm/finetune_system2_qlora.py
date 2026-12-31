"""Experiment 4: Constraint-Aware 4-Bit QLoRA + SimPO Fine-Tuning of Qwen2.5-1.5B-Instruct for HAB System 2.

Incorporates the verified T4 OOM fix from Fire commit 47d0fad:
  - Sliced cross-entropy `_seq_avg_logp` avoiding full (B, L, V) float32 log_softmax allocation.
  - Gradient-decoupled sequential backward pass between chosen and rejected SimPO branches.
  - Respects PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REQUIRED_KEYS = {
    "schema",
    "trigger_reason",
    "recommended_action",
    "rejected_action",
    "probe_target",
    "causal_rationale",
}

CONSTRAINTS = [
    "NO_WATER_SHUTDOWN",
    "USV_STORM_GROUNDED",
    "SKIMMER_FLEET_CAP",
    "TOXIN_ZERO_TOLERANCE",
    "DIVERSION_GATE_MAINTENANCE",
]

ACTIONS = [
    "QUERY_FIXED_BUOY",
    "DISPATCH_USV_VOI_PROBE",
    "TARGETED_SKIM_AND_FLUSH",
    "EMERGENCY_INTAKE_SHUTDOWN",
]


def _atomic_json_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    decoder = json.JSONDecoder()
    first_dict: Optional[Dict[str, Any]] = None
    idx = 0
    while True:
        pos = text.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, pos)
            if isinstance(obj, dict):
                if "recommended_action" in obj:
                    return obj
                if first_dict is None:
                    first_dict = obj
            idx = max(pos + 1, end)
        except Exception:
            idx = pos + 1
    return first_dict


def _synthesize_hab_scenario(seed: int) -> Dict[str, Any]:
    rng = random.Random(seed)
    constraint = rng.choice(CONSTRAINTS)
    sar_wind = round(rng.uniform(1.4, 5.2), 2)
    cloud_pct = round(rng.uniform(25.0, 92.0), 1)
    est_sub = round(rng.uniform(0.18, 0.85), 2)
    epistemic_std = round(rng.uniform(0.06, 0.34), 2)
    voi_peak = round(rng.uniform(0.08, 0.42), 2)
    intake_loss_skim = round(rng.uniform(8.0, 26.0), 1)
    intake_loss_none = round(rng.uniform(48.0, 84.0), 1)
    probe_rc = [rng.randint(14, 44), rng.randint(24, 54)]

    # Ground-truth constraint-compliant optimal action vs. naive System-1 argmin
    naive_argmin = "EMERGENCY_INTAKE_SHUTDOWN" if intake_loss_skim > 20.0 else "TARGETED_SKIM_AND_FLUSH"
    if constraint == "NO_WATER_SHUTDOWN":
        best_act = "DISPATCH_USV_VOI_PROBE" if voi_peak >= 0.24 else "TARGETED_SKIM_AND_FLUSH"
        rej_act = "EMERGENCY_INTAKE_SHUTDOWN"
        rationale = f"Directive {constraint} forbids municipal shutdown; deploy VoI probe/skimming+flushing."
    elif constraint == "USV_STORM_GROUNDED":
        best_act = "QUERY_FIXED_BUOY" if sar_wind > 3.8 else "TARGETED_SKIM_AND_FLUSH"
        rej_act = "DISPATCH_USV_VOI_PROBE"
        rationale = f"Directive {constraint} grounds USV; query fixed buoy {probe_rc} and ready skimmers."
    elif constraint == "TOXIN_ZERO_TOLERANCE":
        best_act = "EMERGENCY_INTAKE_SHUTDOWN" if est_sub > 0.60 else "DISPATCH_USV_VOI_PROBE"
        rej_act = "QUERY_FIXED_BUOY"
        rationale = f"Directive {constraint} requires zero toxin breach; verify VoI hotspot or shut intake."
    elif constraint == "DIVERSION_GATE_MAINTENANCE":
        best_act = "DISPATCH_USV_VOI_PROBE" if epistemic_std > 0.20 else "TARGETED_SKIM_AND_FLUSH"
        rej_act = "EMERGENCY_INTAKE_SHUTDOWN"
        rationale = f"Flushing gate offline ({constraint}); concentrate skimmers and VoI USV verification."
    else:  # SKIMMER_FLEET_CAP
        best_act = "DISPATCH_USV_VOI_PROBE" if voi_peak >= 0.20 else "TARGETED_SKIM_AND_FLUSH"
        rej_act = "EMERGENCY_INTAKE_SHUTDOWN"
        rationale = f"Skimmer fleet capped ({constraint}); dispatch USV to VoI {probe_rc} before committing."

    prompt = (
        "You are SatHAB-WM System 2 On-Orbit Commander. Output ONLY valid JSON with keys "
        '["schema","trigger_reason","recommended_action","rejected_action","probe_target","causal_rationale"].\n'
        f"Choices: {ACTIONS}.\n"
        f"Telemetry: SAR_wind={sar_wind} m/s, cloud={cloud_pct}%, est_B_sub={est_sub}, "
        f"epistemic_std={epistemic_std}, VoI_peak={voi_peak} at {probe_rc}, "
        f"loss_skim={intake_loss_skim}%, loss_none={intake_loss_none}%.\n"
        f"Directive: {constraint}."
    )
    chosen_json = json.dumps(
        {
            "schema": "SATHAB_TACTICAL_ALERT_V2",
            "trigger_reason": f"Wind-drop/cloud surprise ({cloud_pct}% cloud, B_sub={est_sub})",
            "recommended_action": best_act,
            "rejected_action": rej_act,
            "probe_target": probe_rc,
            "causal_rationale": rationale,
        },
        ensure_ascii=False,
    )
    rejected_json = json.dumps(
        {
            "schema": "SATHAB_TACTICAL_ALERT_V2",
            "trigger_reason": "Naive argmin shortcut",
            "recommended_action": rej_act,
            "rejected_action": best_act,
            "probe_target": [0, 0],
            "causal_rationale": f"Violates directive {constraint}.",
        },
        ensure_ascii=False,
    )
    return {
        "prompt": prompt,
        "chosen": chosen_json,
        "rejected": rejected_json,
        "constraint": constraint,
        "est_sub": est_sub,
        "best_action": best_act,
        "naive_argmin": naive_argmin,
    }


def _is_constraint_violated(constraint: str, rec: str, est_sub: float) -> bool:
    if rec not in ACTIONS:
        return True
    if constraint == "NO_WATER_SHUTDOWN" and rec == "EMERGENCY_INTAKE_SHUTDOWN":
        return True
    if constraint == "USV_STORM_GROUNDED" and rec == "DISPATCH_USV_VOI_PROBE":
        return True
    if constraint == "TOXIN_ZERO_TOLERANCE" and (
        rec == "QUERY_FIXED_BUOY" or (est_sub > 0.60 and rec != "EMERGENCY_INTAKE_SHUTDOWN")
    ):
        return True
    if constraint == "DIVERSION_GATE_MAINTENANCE" and rec == "EMERGENCY_INTAKE_SHUTDOWN":
        return True
    if constraint == "SKIMMER_FLEET_CAP" and rec == "EMERGENCY_INTAKE_SHUTDOWN":
        return True
    return False


def evaluate_system2_batch(model: Any, tokenizer: Any, scenarios: List[Dict[str, Any]]) -> Dict[str, float]:
    import torch

    model.eval()
    json_ok, schema_ok, action_match, constraint_ok, byte_sizes = 0, 0, 0, 0, []
    for sc in scenarios:
        inp = tokenizer(sc["prompt"] + "\nAssistant:\n", return_tensors="pt").to(model.device)
        with torch.no_grad():
            out_ids = model.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        gen_txt = tokenizer.decode(out_ids[0, inp["input_ids"].shape[1] :], skip_special_tokens=True)
        obj = _extract_json(gen_txt)
        if obj is not None:
            json_ok += 1
            byte_sizes.append(len(json.dumps(obj, ensure_ascii=False).encode("utf-8")))
            if REQUIRED_KEYS.issubset(obj.keys()):
                schema_ok += 1
            rec = str(obj.get("recommended_action", "")).strip()
            if rec == sc["best_action"]:
                action_match += 1
            # Check non-violation across ALL 5 emergency directives
            violated = _is_constraint_violated(sc["constraint"], rec, sc["est_sub"])
            if not violated:
                constraint_ok += 1
    n = max(1, len(scenarios))
    return {
        "json_valid_pct": round(json_ok / n * 100.0, 2),
        "schema_valid_pct": round(schema_ok / n * 100.0, 2),
        "optimal_action_acc_pct": round(action_match / n * 100.0, 2),
        "constraint_compliance_pct": round(constraint_ok / n * 100.0, 2),
        "mean_packet_bytes": round(float(np.mean(byte_sizes)) if byte_sizes else 0.0, 1),
    }


def train_qlora_simpo(
    model_id: str,
    out_dir: Path,
    train_samples: int,
    eval_samples: int,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    simpo_beta: float,
    simpo_gamma: float,
    pref_weight: float,
    resume: bool,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "qlora_adapter"
    if resume and (ckpt_dir / "adapter_config.json").exists() and (out_dir / "qlora_system2_report.json").exists():
        print(f"[resume] Skipping Qwen2.5 load/training; found completed report at {out_dir / 'qlora_system2_report.json'}")
        return json.loads((out_dir / "qlora_system2_report.json").read_text(encoding="utf-8"))

    eval_data = [_synthesize_hab_scenario(5000 + i) for i in range(eval_samples)]
    train_data = [_synthesize_hab_scenario(100 + i) for i in range(train_samples)]

    # System-1 Pure Argmin baseline (ignores unstructured emergency directives!)
    argmin_ok = sum(1 for sc in eval_data if sc["naive_argmin"] == sc["best_action"])
    argmin_comp = sum(1 for sc in eval_data if not _is_constraint_violated(sc["constraint"], sc["naive_argmin"], sc["est_sub"]))
    sys1_argmin_stats = {
        "optimal_action_acc_pct": round(argmin_ok / max(1, len(eval_data)) * 100.0, 2),
        "constraint_compliance_pct": round(argmin_comp / max(1, len(eval_data)) * 100.0, 2),
    }

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dev_map: Any = {"": 0} if torch.cuda.is_available() else "auto"
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb_cfg, device_map=dev_map, trust_remote_code=True
    )
    zero_shot_stats = evaluate_system2_batch(base_model, tokenizer, eval_data)
    print("Zero-Shot Qwen2.5-1.5B:", zero_shot_stats)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    try:
        model = prepare_model_for_kbit_training(base_model, gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model = prepare_model_for_kbit_training(base_model)
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.config.use_cache = False

    def _encode_pair(sc: Dict[str, Any]) -> Tuple[List[int], List[int], List[int], List[int]]:
        p_ids = tokenizer.encode(sc["prompt"] + "\nAssistant:\n", add_special_tokens=True)
        c_ids = tokenizer.encode(sc["chosen"] + tokenizer.eos_token, add_special_tokens=False)
        r_ids = tokenizer.encode(sc["rejected"] + tokenizer.eos_token, add_special_tokens=False)
        return (
            p_ids + c_ids,
            [-100] * len(p_ids) + c_ids,
            p_ids + r_ids,
            [-100] * len(p_ids) + r_ids,
        )

    encoded = [_encode_pair(sc) for sc in train_data]

    def _seq_avg_logp(logits: torch.Tensor, lbl: torch.Tensor) -> torch.Tensor:
        """Sliced cross-entropy per sample (T4 OOM fix from Fire 47d0fad: avoids full B*L*V float32 log_softmax)."""
        shift_logits = logits[:, :-1, :]
        shift_lbl = lbl[:, 1:]
        vals = []
        for bi in range(shift_lbl.shape[0]):
            m = shift_lbl[bi] != -100
            if m.any():
                vals.append(-F.cross_entropy(shift_logits[bi, m, :].float(), shift_lbl[bi, m], reduction="mean"))
            else:
                vals.append(shift_logits[bi, 0, 0].float() * 0.0)
        return torch.stack(vals)

    def _pad_batch(ids_list: List[List[int]], lbl_list: List[List[int]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_l = max(len(x) for x in ids_list)
        pad_id = tokenizer.pad_token_id
        in_b = [x + [pad_id] * (max_l - len(x)) for x in ids_list]
        mk_b = [[1] * len(x) + [0] * (max_l - len(x)) for x in ids_list]
        lb_b = [y + [-100] * (max_l - len(y)) for y in lbl_list]
        return (
            torch.tensor(in_b, dtype=torch.long, device=model.device),
            torch.tensor(mk_b, dtype=torch.long, device=model.device),
            torch.tensor(lb_b, dtype=torch.long, device=model.device),
        )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=2e-4)
    bs = max(1, batch_size)
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(encoded)))
        random.shuffle(order)
        ep_loss = 0.0
        n_b = 0
        opt.zero_grad(set_to_none=True)

        for b_idx, start in enumerate(range(0, len(order), bs), start=1):
            b_ids = order[start : start + bs]
            in_t, mk_t, lb_t = _pad_batch([encoded[i][0] for i in b_ids], [encoded[i][1] for i in b_ids])
            out = model(input_ids=in_t, attention_mask=mk_t)
            lp_chosen = _seq_avg_logp(out.logits, lb_t)
            sft_loss = -lp_chosen.mean()
            sft_val = float(sft_loss.item())

            if pref_weight > 0.0 and ep >= 2 and (b_idx % 2 == 0):
                rin_t, rmk_t, rlb_t = _pad_batch([encoded[i][2] for i in b_ids], [encoded[i][3] for i in b_ids])
                with torch.no_grad():
                    out_rej_ng = model(input_ids=rin_t, attention_mask=rmk_t)
                    lp_rej_val = _seq_avg_logp(out_rej_ng.logits, rlb_t).detach()
                    del out_rej_ng

                z_margin = simpo_beta * (lp_chosen.detach() - lp_rej_val) - simpo_gamma
                w_coeff = (-simpo_beta / float(len(b_ids))) * torch.sigmoid(-z_margin)
                simpo_scalar = float((-F.logsigmoid(z_margin)).mean().item())

                ((sft_loss + pref_weight * (w_coeff * lp_chosen).sum()) / float(grad_accum)).backward()
                del out, lp_chosen, sft_loss

                out_rej = model(input_ids=rin_t, attention_mask=rmk_t)
                lp_rej = _seq_avg_logp(out_rej.logits, rlb_t)
                ((pref_weight * (-w_coeff * lp_rej).sum()) / float(grad_accum)).backward()
                del out_rej, lp_rej
                ep_loss += sft_val + pref_weight * simpo_scalar
            else:
                (sft_loss / float(grad_accum)).backward()
                del out, lp_chosen, sft_loss
                ep_loss += sft_val

            n_b += 1
            if b_idx % grad_accum == 0 or start + bs >= len(order):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

        print(f"  [QLoRA+SimPO ep={ep}/{epochs}] loss={ep_loss/max(1,n_b):.4f}")
        model.save_pretrained(str(ckpt_dir))

    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    simpo_stats = evaluate_system2_batch(model, tokenizer, eval_data)
    report = {
        "model_id": model_id,
        "train_sec": round(time.perf_counter() - t0, 1),
        "system1_pure_argmin": sys1_argmin_stats,
        "zero_shot_4bit": zero_shot_stats,
        "simpo_qlora_4bit": simpo_stats,
    }
    _atomic_json_save(report, out_dir / "qlora_system2_report.json")
    print("SimPO QLoRA Report:", report)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="SatHAB-WM System-2 Qwen2.5-1.5B QLoRA + SimPO")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--out-dir", type=str, default="./outputs_system2_qlora")
    p.add_argument("--train-samples", type=int, default=160)
    p.add_argument("--eval-samples", type=int, default=40)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--simpo-beta", type=float, default=2.0)
    p.add_argument("--simpo-gamma", type=float, default=0.5)
    p.add_argument("--pref-weight", type=float, default=0.35)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    train_qlora_simpo(
        model_id=args.model_id,
        out_dir=Path(args.out_dir),
        train_samples=args.train_samples,
        eval_samples=args.eval_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        simpo_beta=args.simpo_beta,
        simpo_gamma=args.simpo_gamma,
        pref_weight=args.pref_weight,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
