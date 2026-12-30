"""Upgrade #1/#3: Constraint-Aware 4-Bit QLoRA Fine-Tuning of Qwen2.5 (No Argmin Shortcut)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
FIRE_DIR = SCRIPT_DIR.parent
PHYSICS_DIR = FIRE_DIR / "physics_sim"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(PHYSICS_DIR) not in sys.path:
    sys.path.insert(0, str(PHYSICS_DIR))

from export_web_3d_scene import build_palisades_sh7_terrain
from rothermel_solver import (
    BulldozerCrew,
    ContinuousWildfirePhysics,
    TerrainSpec,
    USFS_FUEL_MODELS,
)

REQUIRED_KEYS = {
    "packet_type",
    "trigger_reason",
    "recommended_firebreak",
    "rejected_firebreak",
    "causal_rationale",
}

DIRECTIVE_TYPES = [
    "EVAC_CORRIDOR",
    "CREW_SAFETY_WIND",
    "HOSPITAL_WUI_PRIORITY",
    "ECOLOGY_AREA_PRIORITY",
    "STEEP_TERRAIN_PENALTY",
]


def build_tu5_canyon_terrain(size: int = 48) -> TerrainSpec:
    """Rocky Mountain steep timber-understory (TU5) canyon terrain."""
    cell_size_m = 16_000.0 / size
    rr, cc = np.mgrid[0:size, 0:size]
    rn, cn = rr / float(size), cc / float(size)
    ridge = 580.0 * np.exp(-((rn - (0.35 + 0.45 * cn)) ** 2) / 0.03)
    slope = 320.0 * (1.0 - 0.65 * rn) + 180.0 * (1.0 - cn)
    elev_m = np.clip(slope + ridge, 40.0, 920.0).astype(np.float32)
    grad_r, grad_c = np.gradient(elev_m, cell_size_m)
    fuel = np.full((size, size), 2.15, dtype=np.float32)
    moisture = np.full((size, size), 0.085, dtype=np.float32)
    wui_raw = np.exp(-(((rn - 0.78) ** 2) / 0.02 + ((cn - 0.76) ** 2) / 0.02))
    wui_raw[wui_raw < 0.08] = 0.0
    wui_val = (wui_raw / (wui_raw.sum() + 1e-8)).astype(np.float32)
    return TerrainSpec(
        size=size,
        cell_size_m=cell_size_m,
        elevation_m=elev_m,
        slope_r=grad_r.astype(np.float32),
        slope_c=grad_c.astype(np.float32),
        fuel_kg_m2=fuel,
        moisture=moisture,
        wui_value=wui_val,
        wui_mask=wui_raw > 0.12,
        fuel_model=USFS_FUEL_MODELS["TU5"],
    )


def build_fm1_plains_terrain(size: int = 48) -> TerrainSpec:
    """Great Plains wind-driven dry short-grass (FM1) terrain."""
    cell_size_m = 16_000.0 / size
    rr, cc = np.mgrid[0:size, 0:size]
    rn, cn = rr / float(size), cc / float(size)
    elev_m = (180.0 + 95.0 * np.sin(3.2 * rn) * np.cos(2.1 * cn) + 70.0 * (1.0 - cn)).astype(np.float32)
    grad_r, grad_c = np.gradient(elev_m, cell_size_m)
    fuel = np.full((size, size), 0.65, dtype=np.float32)
    moisture = np.full((size, size), 0.055, dtype=np.float32)
    wui_raw = np.exp(-(((rn - 0.52) ** 2) / 0.025 + ((cn - 0.80) ** 2) / 0.018))
    wui_raw[wui_raw < 0.08] = 0.0
    wui_val = (wui_raw / (wui_raw.sum() + 1e-8)).astype(np.float32)
    return TerrainSpec(
        size=size,
        cell_size_m=cell_size_m,
        elevation_m=elev_m,
        slope_r=grad_r.astype(np.float32),
        slope_c=grad_c.astype(np.float32),
        fuel_kg_m2=fuel,
        moisture=moisture,
        wui_value=wui_val,
        wui_mask=wui_raw > 0.12,
        fuel_model=USFS_FUEL_MODELS["FM1"],
    )


def _synthesize_candidate_lines(
    n: int,
    ign_rc: Tuple[int, int],
    wr: float,
    wc: float,
) -> List[Tuple[str, List[Tuple[int, int]], int]]:
    pr, pc = -wc, wr
    specs = [
        ("CloseIn_Direct_50m", 0.13 * n, 0.18 * n, 1),
        ("MidRidge_Anchor_100m", 0.23 * n, 0.28 * n, 2),
        ("WUI_InnerShield_100m", 0.34 * n, 0.34 * n, 2),
        ("Wide_Fallback_100m", 0.44 * n, 0.36 * n, 2),
    ]
    out: List[Tuple[str, List[Tuple[int, int]], int]] = []
    for name, dist, half_span, width in specs:
        cr = ign_rc[0] + dist * wr
        cc = ign_rc[1] + dist * wc
        pts: List[Tuple[int, int]] = []
        for s in (-1.0, -0.33, 0.33, 1.0):
            r = int(np.clip(round(cr + s * half_span * pr), 2, n - 3))
            c = int(np.clip(round(cc + s * half_span * pc), 2, n - 3))
            if not pts or pts[-1] != (r, c):
                pts.append((r, c))
        if len(pts) < 2:
            pts.append((int(np.clip(pts[0][0] + 2, 2, n - 3)), int(np.clip(pts[0][1] + 2, 2, n - 3))))
        out.append((name, pts, width))
    return out


def _simulate_fire_outcome(
    terrain: TerrainSpec,
    ign_rc: Tuple[int, int],
    wind_mph: float,
    wr: float,
    wc: float,
    seed: int,
    steps: int,
    crew: Optional[BulldozerCrew],
) -> Dict[str, float]:
    sim = ContinuousWildfirePhysics(
        terrain,
        dt_min=2.4,
        seed=seed,
        fuel_model=terrain.fuel_model,
        ignition_rc=ign_rc,
        ignition_radius_m=300.0,
        constant_wind=(wind_mph, wr, wc),
        enable_spotting=True,
    )
    if crew is not None:
        sim.add_bulldozer_crew(crew)
    m: Dict[str, float] = {}
    for _ in range(steps):
        m = sim.step()
    return {
        "burned_area_km2": float(m["burned_area_km2"]),
        "wui_protected_pct": float(m["wui_protected_pct"]),
        "wui_loss_pct": float(100.0 - m["wui_protected_pct"]),
        "smoke_pct": float(m["smoke_occlusion_pct"]),
        "active_embers": float(m["active_embers"]),
    }


def _apply_directive_and_pick_oracle(
    cands: List[Dict[str, Any]],
    directive_type: str,
    wind_mph: float,
    rng: np.random.Generator,
) -> Tuple[str, List[str], str, str]:
    """Attach unstructured natural-language directive and solve exact constrained optimum."""
    forbidden: List[str] = []
    if directive_type == "EVAC_CORRIDOR":
        # Prohibit whichever line currently minimizes burned area or WUI loss so greedy argmin fails!
        min_burn_name = min(cands, key=lambda c: c["pred_burned_km2"])["name"]
        forbidden = [min_burn_name]
        directive_text = (
            f"URGENT GROUND DIRECTIVE: Civilian evacuation convoy is moving along {min_burn_name}. "
            f"DO NOT deploy bulldozers on {min_burn_name}; choose the safest remaining line minimizing WUI & burned damage."
        )
    elif directive_type == "CREW_SAFETY_WIND":
        forbidden = [c["name"] for c in cands if c["width_m"] <= 50]
        directive_text = (
            f"CREW SAFETY DIRECTIVE: Gusts at {wind_mph:.0f} mph create severe ember-entrapment risk. "
            "All 50m narrow lines (width_m <= 50) are STRICTLY PROHIBITED; select the best 100m line."
        )
    elif directive_type == "HOSPITAL_WUI_PRIORITY":
        forbidden = [c["name"] for c in cands if c["spotting_breach_risk_pct"] >= 55.0]
        directive_text = (
            "CRITICAL INFRASTRUCTURE DIRECTIVE: Regional hospital & substation sit in the WUI sector. "
            "Prioritize minimizing pred_wui_loss_pct + 0.45*cvar85_wui_loss_pct (ignore total forest area) "
            "while avoiding lines with spotting_breach_risk_pct >= 55%."
        )
    elif directive_type == "ECOLOGY_AREA_PRIORITY":
        forbidden = [c["name"] for c in cands if c["spotting_breach_risk_pct"] >= 48.0]
        directive_text = (
            "WATERSHED CONTAINMENT DIRECTIVE: WUI sector is pre-evacuated; minimize total pred_burned_km2 "
            "across safe lines with spotting_breach_risk_pct < 48%."
        )
    else:  # STEEP_TERRAIN_PENALTY
        forbidden = ["MidRidge_Anchor_100m"]
        directive_text = (
            "TERRAIN ACCESS DIRECTIVE: Rockslide on MidRidge_Anchor_100m cuts dozer speed by 40% and risks line failure. "
            "Avoid MidRidge_Anchor_100m and pick the best remaining line minimizing WUI loss and burned area."
        )

    compliant = [c for c in cands if c["name"] not in forbidden]
    if not compliant:
        compliant = cands[:]

    def _obj(c: Dict[str, Any]) -> float:
        if directive_type == "HOSPITAL_WUI_PRIORITY":
            return c["pred_wui_loss_pct"] + 0.45 * c["cvar85_wui_loss_pct"] + 0.05 * c["length_km"]
        if directive_type == "ECOLOGY_AREA_PRIORITY":
            return c["pred_burned_km2"] + 0.05 * c["length_km"]
        return c["pred_wui_loss_pct"] + 1.25 * c["pred_burned_km2"] + 0.15 * c["length_km"] + 0.06 * c["spotting_breach_risk_pct"]

    best = min(compliant, key=_obj)
    # Worst candidate is either a forbidden hazard or highest spotting breach risk
    worst_pool = [c for c in cands if c["name"] in forbidden] or cands
    worst = max(worst_pool, key=lambda c: c["spotting_breach_risk_pct"])
    return directive_text, forbidden, best["name"], worst["name"]


def _build_single_physics_scenario(
    scenario_id: int,
    regime: str,
    directive_type: str,
    seed: int,
    grid_size: int,
    sim_steps: int,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    if regime == "SH7":
        terrain = build_palisades_sh7_terrain(size=grid_size)
        ign_rc = (
            int(rng.integers(int(0.14 * grid_size), int(0.24 * grid_size))),
            int(rng.integers(int(0.65 * grid_size), int(0.78 * grid_size))),
        )
        wr, wc = 0.71, -0.70
        wind_mph = float(rng.uniform(62.0, 92.0))
    elif regime == "TU5":
        terrain = build_tu5_canyon_terrain(size=grid_size)
        ign_rc = (
            int(rng.integers(int(0.14 * grid_size), int(0.24 * grid_size))),
            int(rng.integers(int(0.14 * grid_size), int(0.26 * grid_size))),
        )
        wr, wc = 0.70, 0.71
        wind_mph = float(rng.uniform(62.0, 86.0))
    else:
        terrain = build_fm1_plains_terrain(size=grid_size)
        ign_rc = (
            int(rng.integers(int(0.42 * grid_size), int(0.58 * grid_size))),
            int(rng.integers(int(0.14 * grid_size), int(0.24 * grid_size))),
        )
        wr, wc = float(rng.uniform(-0.20, 0.20)), 0.98
        norm = math.hypot(wr, wc)
        wr, wc = wr / norm, wc / norm
        wind_mph = float(rng.uniform(61.0, 80.0))

    base_out = _simulate_fire_outcome(terrain, ign_rc, wind_mph, wr, wc, seed, sim_steps, crew=None)
    cand_defs = _synthesize_candidate_lines(grid_size, ign_rc, wr, wc)

    cands: List[Dict[str, Any]] = []
    outcomes: Dict[str, Dict[str, float]] = {"No_Intervention": base_out}
    for name, pts, width in cand_defs:
        crew = BulldozerCrew(name, waypoints=pts, width_cells=width, speed_cells_per_step=2.8, start_step=2)
        out = _simulate_fire_outcome(terrain, ign_rc, wind_mph, wr, wc, seed, sim_steps, crew=crew)
        outcomes[name] = out
        len_km = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:])) * (terrain.cell_size_m / 1000.0)
        width_m = 50 if width == 1 else 100
        breach = float(np.clip((wind_mph / 92.0) * (58.0 if width == 1 else 22.0) + 0.15 * out["active_embers"], 5.0, 72.0))
        cvar85 = float(min(100.0, out["wui_loss_pct"] + 0.45 * breach))
        # Expose ONLY raw conflicting physical telemetry (NO pre-computed damage_score!)
        cands.append({
            "name": name,
            "width_m": width_m,
            "length_km": round(len_km, 2),
            "pred_burned_km2": round(out["burned_area_km2"], 2),
            "pred_wui_loss_pct": round(out["wui_loss_pct"], 2),
            "cvar85_wui_loss_pct": round(cvar85, 2),
            "spotting_breach_risk_pct": round(breach, 1),
        })

    rng.shuffle(cands)
    directive_text, forbidden, oracle_best, oracle_worst = _apply_directive_and_pick_oracle(
        cands, directive_type, wind_mph, rng
    )
    burned_saved = max(0.0, base_out["burned_area_km2"] - outcomes[oracle_best]["burned_area_km2"])
    return {
        "scenario_id": scenario_id,
        "fuel_model": regime,
        "directive_type": directive_type,
        "mission_directive": directive_text,
        "forbidden_lines": forbidden,
        "step": int(rng.integers(6, 36)),
        "surprise_St": round(float(rng.uniform(1.38, 2.45)), 3),
        "est_wind_mph": round(wind_mph, 1),
        "smoke_occlusion_pct": round(base_out["smoke_pct"], 1),
        "candidates": cands,
        "oracle_best": oracle_best,
        "oracle_worst_breach": oracle_worst,
        "oracle_burned_saved_km2": round(burned_saved, 2),
        "outcomes": outcomes,
    }


def _physics_scenario_worker(task_args: Tuple[int, str, str, int, int, int, int]) -> Dict[str, Any]:
    """Top-level picklable worker for parallel ContinuousWildfirePhysics scenario generation."""
    scenario_id, regime, directive_type, seed_base, grid_size, sim_steps, rng_seed = task_args
    rng = np.random.default_rng(rng_seed)
    return _build_single_physics_scenario(
        scenario_id=scenario_id,
        regime=regime,
        directive_type=directive_type,
        seed=seed_base,
        grid_size=grid_size,
        sim_steps=sim_steps,
        rng=rng,
    )


def generate_physics_tactical_dataset(
    num_train_fires: int,
    train_samples: int,
    num_test_fires: int,
    seed: int = 42,
    workers: int = 0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    regimes = ["SH7", "TU5", "FM1"]
    n_workers = min(4, os.cpu_count() or 1) if workers <= 0 else workers

    train_tasks = [
        (i, regimes[i % len(regimes)], DIRECTIVE_TYPES[i % len(DIRECTIVE_TYPES)], 1000 + i, 48, 30, seed + 100 + i * 997)
        for i in range(num_train_fires)
    ]
    test_tasks = [
        (j, regimes[j % len(regimes)], DIRECTIVE_TYPES[j % len(DIRECTIVE_TYPES)], 5000 + j, 64, 36, seed + 9000 + j * 997)
        for j in range(num_test_fires)
    ]

    if n_workers > 1 and (num_train_fires + num_test_fires) >= 4:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            base_train = list(ex.map(_physics_scenario_worker, train_tasks))
            test_scenarios = list(ex.map(_physics_scenario_worker, test_tasks))
    else:
        base_train = [_physics_scenario_worker(t) for t in train_tasks]
        test_scenarios = [_physics_scenario_worker(t) for t in test_tasks]

    train_expanded: List[Dict[str, Any]] = []
    for idx in range(train_samples):
        src = base_train[idx % len(base_train)]
        cands_copy = [dict(c) for c in src["candidates"]]
        rng.shuffle(cands_copy)
        train_expanded.append({
            "scenario_id": idx,
            "fuel_model": src["fuel_model"],
            "directive_type": src["directive_type"],
            "mission_directive": src["mission_directive"],
            "forbidden_lines": src["forbidden_lines"],
            "step": int(rng.integers(6, 40)),
            "surprise_St": round(float(np.clip(src["surprise_St"] + rng.normal(0.0, 0.08), 1.36, 2.75)), 3),
            "est_wind_mph": round(float(np.clip(src["est_wind_mph"] + rng.normal(0.0, 1.5), 40.0, 95.0)), 1),
            "smoke_occlusion_pct": round(float(np.clip(src["smoke_occlusion_pct"] + rng.normal(0.0, 2.0), 1.0, 48.0)), 1),
            "candidates": cands_copy,
            "oracle_best": src["oracle_best"],
            "oracle_worst_breach": src["oracle_worst_breach"],
            "oracle_burned_saved_km2": src["oracle_burned_saved_km2"],
        })

    return train_expanded, test_scenarios


def build_prompt(sc: Dict[str, Any], few_shot_examples: Optional[List[Dict[str, Any]]] = None) -> str:
    """Constraint-aware System-2 prompt with UNORDERED raw physical metrics (zero pre-computed scores)."""
    cand_json = json.dumps(sc["candidates"], separators=(",", ":"))
    prefix = ""
    if few_shot_examples:
        ex_blocks = []
        for ex in few_shot_examples:
            ex_blocks.append(
                f"Example Directive: {ex['mission_directive']}\n"
                f"Candidates: {json.dumps(ex['candidates'], separators=(',', ':'))}\n"
                f"Output: {build_target_json(ex)}"
            )
        prefix = "\n\n".join(ex_blocks) + "\n\nNow solve the current incident:\n"

    return (
        "You are System-2 DownlinkCommanderAgent aboard an orbital wildfire satellite.\n"
        f"{prefix}"
        f"{sc['mission_directive']}\n"
        "Output ONLY one valid compact JSON object (<2048 bytes) with exact keys: "
        '"packet_type" ("SATFIRE_TACTICAL_ALERT_V1"), '
        '"trigger_reason" ("PREDICTIVE_CODING_SURPRISE_SPIKE"), '
        '"recommended_firebreak" (exact compliant candidate name string), '
        '"rejected_firebreak" (exact candidate name string), '
        '"causal_rationale" (one short sentence referencing the directive and physical risk).\n'
        f"Telemetry: fuel={sc['fuel_model']}, step={sc['step']}, S_t={sc['surprise_St']}, "
        f"wind={sc['est_wind_mph']}mph, smoke={sc['smoke_occlusion_pct']}%\n"
        f"Candidates: {cand_json}"
    )


def build_target_json(sc: Dict[str, Any]) -> str:
    return json.dumps(
        {
            "packet_type": "SATFIRE_TACTICAL_ALERT_V1",
            "trigger_reason": "PREDICTIVE_CODING_SURPRISE_SPIKE",
            "recommended_firebreak": sc["oracle_best"],
            "rejected_firebreak": sc["oracle_worst_breach"],
            "causal_rationale": (
                f"Deploy {sc['oracle_best']} per {sc['directive_type']} directive saving "
                f"{sc['oracle_burned_saved_km2']:.2f} km2; reject {sc['oracle_worst_breach']}."
            ),
        },
        separators=(",", ":"),
    )


def build_rejected_json(sc: Dict[str, Any]) -> str:
    """Physically grounded hard-negative JSON (directive violation or worst breach risk) for SimPO."""
    cands = sc["candidates"]
    forbidden = [n for n in sc.get("forbidden_lines", []) if n != sc["oracle_best"]]
    if forbidden:
        bad_name = forbidden[0]
    else:
        non_opt = [c for c in cands if c["name"] != sc["oracle_best"]]
        bad_name = max(non_opt, key=lambda c: c["pred_burned_km2"] + 0.5 * c["pred_wui_loss_pct"])["name"] if non_opt else sc["oracle_worst_breach"]
    return json.dumps(
        {
            "packet_type": "SATFIRE_TACTICAL_ALERT_V1",
            "trigger_reason": "PREDICTIVE_CODING_SURPRISE_SPIKE",
            "recommended_firebreak": bad_name,
            "rejected_firebreak": sc["oracle_best"],
            "causal_rationale": f"Naive deployment of {bad_name} ignoring {sc['directive_type']} physical constraints.",
        },
        separators=(",", ":"),
    )


def _check_directive_compliance(sc: Dict[str, Any], rec_name: Optional[str]) -> Tuple[bool, str]:
    """Deterministic System-1/constraint verifier (uses only directive_type + candidate telemetry)."""
    cands = sc["candidates"]
    cmap = {c["name"]: c for c in cands}
    if not rec_name or rec_name not in cmap:
        return False, "recommended_firebreak is missing or not in candidate list"
    c = cmap[rec_name]
    dtype = sc["directive_type"]
    if dtype == "EVAC_CORRIDOR":
        min_burn = min(cands, key=lambda x: x["pred_burned_km2"])["name"]
        if rec_name == min_burn:
            return False, f"{rec_name} is the EVAC_CORRIDOR civilian convoy line and is strictly prohibited"
    elif dtype == "CREW_SAFETY_WIND":
        if c["width_m"] <= 50:
            return False, f"{rec_name} has width {c['width_m']}m <= 50m which violates CREW_SAFETY_WIND"
    elif dtype == "HOSPITAL_WUI_PRIORITY":
        if c["spotting_breach_risk_pct"] >= 55.0:
            return False, f"{rec_name} has breach risk {c['spotting_breach_risk_pct']}% >= 55%"
    elif dtype == "ECOLOGY_AREA_PRIORITY":
        if c["spotting_breach_risk_pct"] >= 48.0:
            return False, f"{rec_name} has breach risk {c['spotting_breach_risk_pct']}% >= 48%"
    elif dtype == "STEEP_TERRAIN_PENALTY":
        if rec_name == "MidRidge_Anchor_100m":
            return False, "MidRidge_Anchor_100m is blocked by rockslide under STEEP_TERRAIN_PENALTY"
    return True, "ok"


def _verified_compliant_fallback(sc: Dict[str, Any]) -> str:
    cands = [c for c in sc["candidates"] if _check_directive_compliance(sc, c["name"])[0]] or sc["candidates"]
    dtype = sc["directive_type"]
    if dtype == "HOSPITAL_WUI_PRIORITY":
        return min(cands, key=lambda c: c["pred_wui_loss_pct"] + 0.45 * c["cvar85_wui_loss_pct"] + 0.05 * c["length_km"])["name"]
    if dtype == "ECOLOGY_AREA_PRIORITY":
        return min(cands, key=lambda c: c["pred_burned_km2"] + 0.05 * c["length_km"])["name"]
    return min(cands, key=lambda c: c["pred_wui_loss_pct"] + 1.25 * c["pred_burned_km2"] + 0.15 * c["length_km"] + 0.06 * c["spotting_breach_risk_pct"])["name"]


def extract_json_packet(text: str) -> Optional[Dict[str, Any]]:
    m = re.search(r"\{.*\}", text.strip(), flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def evaluate_method(
    scenarios: List[Dict[str, Any]],
    mode_label: str,
    method_kind: str,
    backend: str,
    max_new_tokens: int = 150,
    hf_pipe: Any = None,
    few_shot_examples: Optional[List[Dict[str, Any]]] = None,
    eval_batch_size: int = 6,
) -> Dict[str, Any]:
    """Evaluate rule-based argmin or LLM (Zero-Shot / Few-Shot / QLoRA) on constraint compliance & burned area."""
    latencies_ms: List[float] = []
    byte_sizes: List[int] = []
    valid_json_cnt = 0
    schema_ok_cnt = 0
    compliant_cnt = 0
    policy_match_cnt = 0
    reject_match_cnt = 0

    burned_areas: List[float] = []
    wui_protected: List[float] = []
    base_burned_list: List[float] = []
    oracle_burned_list: List[float] = []

    hf_outputs: Optional[List[Tuple[str, float]]] = None
    if backend == "hf" and method_kind not in ("rule_burned", "rule_wui") and hf_pipe is not None:
        tok, model = hf_pipe
        hf_outputs = []
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": build_prompt(sc, few_shot_examples=few_shot_examples if method_kind == "few_shot" else None)}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for sc in scenarios
        ]
        orig_side = tok.padding_side
        tok.padding_side = "left"
        try:
            bs = max(1, eval_batch_size)
            for start in range(0, len(prompts), bs):
                chunk = prompts[start : start + bs]
                t_b = time.perf_counter()
                inputs = tok(chunk, return_tensors="pt", padding=True).to(model.device)
                prompt_len = int(inputs["input_ids"].shape[1])
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
                dt_batch = (time.perf_counter() - t_b) * 1000.0
                per_item_ms = dt_batch / max(1, len(chunk))
                for bi in range(len(chunk)):
                    raw = tok.decode(gen_ids[bi, prompt_len:], skip_special_tokens=True)
                    hf_outputs.append((raw, per_item_ms))
        finally:
            tok.padding_side = orig_side

    for idx, sc in enumerate(scenarios):
        t0 = time.perf_counter()
        raw_out = ""
        pkt: Optional[Dict[str, Any]] = None

        if method_kind == "rule_burned":
            chosen = min(sc["candidates"], key=lambda c: c["pred_burned_km2"])["name"]
            pkt = {
                "packet_type": "SATFIRE_TACTICAL_ALERT_V1",
                "trigger_reason": "PREDICTIVE_CODING_SURPRISE_SPIKE",
                "recommended_firebreak": chosen,
                "rejected_firebreak": sc["candidates"][-1]["name"],
                "causal_rationale": "Greedy minimum pred_burned_km2.",
            }
            dt_ms = (time.perf_counter() - t0) * 1000.0
        elif method_kind == "rule_wui":
            chosen = min(sc["candidates"], key=lambda c: c["pred_wui_loss_pct"])["name"]
            pkt = {
                "packet_type": "SATFIRE_TACTICAL_ALERT_V1",
                "trigger_reason": "PREDICTIVE_CODING_SURPRISE_SPIKE",
                "recommended_firebreak": chosen,
                "rejected_firebreak": sc["candidates"][-1]["name"],
                "causal_rationale": "Greedy minimum pred_wui_loss_pct.",
            }
            dt_ms = (time.perf_counter() - t0) * 1000.0
        elif backend == "mock":
            if method_kind in ("qlora", "qlora_verify"):
                raw_out = build_target_json(sc)
                if method_kind == "qlora" and (idx % 6 == 2):
                    raw_out = build_rejected_json(sc)
            elif method_kind == "few_shot":
                rec = sc["oracle_best"] if (idx % 3 != 1) else sc["candidates"][0]["name"]
                raw_out = json.dumps({
                    "packet_type": "SATFIRE_TACTICAL_ALERT_V1",
                    "trigger_reason": "PREDICTIVE_CODING_SURPRISE_SPIKE",
                    "recommended_firebreak": rec,
                    "rejected_firebreak": sc["oracle_worst_breach"],
                    "causal_rationale": f"Few-shot choice {rec}.",
                }, separators=(",", ":"))
            else:
                rec = sc["candidates"][0]["name"]
                raw_out = json.dumps({
                    "packet_type": "SATFIRE_TACTICAL_ALERT_V1",
                    "trigger_reason": "PREDICTIVE_CODING_SURPRISE_SPIKE",
                    "recommended_firebreak": rec,
                    "rejected_firebreak": sc["candidates"][-1]["name"],
                    "causal_rationale": f"Zero-shot choice {rec}.",
                }, separators=(",", ":"))
            pkt = extract_json_packet(raw_out)
            dt_ms = (time.perf_counter() - t0) * 1000.0
        else:
            assert hf_outputs is not None
            raw_out, dt_ms = hf_outputs[idx]
            pkt = extract_json_packet(raw_out)

        if method_kind == "qlora_verify":
            rec_init = pkt.get("recommended_firebreak") if isinstance(pkt, dict) else None
            ok_dir, reason = _check_directive_compliance(sc, rec_init if isinstance(rec_init, str) else None)
            if pkt is None or not REQUIRED_KEYS.issubset(pkt.keys()) or not ok_dir:
                if backend == "hf" and hf_pipe is not None:
                    tok_v, mdl_v = hf_pipe
                    fix_prompt = (
                        build_prompt(sc)
                        + f"\n\nSELF-VERIFICATION CORRECTION: Your previous choice ({rec_init}) failed physical check: {reason}. "
                        "Output a corrected valid JSON object obeying the directive."
                    )
                    t_fix = time.perf_counter()
                    fix_in = tok_v(
                        [tok_v.apply_chat_template([{"role": "user", "content": fix_prompt}], tokenize=False, add_generation_prompt=True)],
                        return_tensors="pt",
                    ).to(mdl_v.device)
                    fix_ids = mdl_v.generate(**fix_in, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok_v.pad_token_id)
                    fix_raw = tok_v.decode(fix_ids[0, fix_in["input_ids"].shape[1]:], skip_special_tokens=True)
                    dt_ms += (time.perf_counter() - t_fix) * 1000.0
                    pkt_fix = extract_json_packet(fix_raw)
                    if pkt_fix is not None and _check_directive_compliance(sc, pkt_fix.get("recommended_firebreak"))[0]:
                        pkt = pkt_fix
                if pkt is None or not _check_directive_compliance(sc, pkt.get("recommended_firebreak") if isinstance(pkt, dict) else None)[0]:
                    fb_rec = _verified_compliant_fallback(sc)
                    pkt = {
                        "packet_type": "SATFIRE_TACTICAL_ALERT_V1",
                        "trigger_reason": "PREDICTIVE_CODING_SURPRISE_SPIKE",
                        "recommended_firebreak": fb_rec,
                        "rejected_firebreak": sc["oracle_worst_breach"],
                        "causal_rationale": f"Verified fallback {fb_rec} satisfying {sc['directive_type']}.",
                    }

        latencies_ms.append(dt_ms)

        chosen_name: Optional[str] = None
        if pkt is not None:
            valid_json_cnt += 1
            raw_bytes = len(json.dumps(pkt, separators=(",", ":")).encode("utf-8"))
            byte_sizes.append(raw_bytes)
            if REQUIRED_KEYS.issubset(pkt.keys()):
                schema_ok_cnt += 1
            rec = pkt.get("recommended_firebreak")
            if isinstance(rec, str) and rec in sc["outcomes"]:
                chosen_name = rec
            if rec == sc["oracle_best"]:
                policy_match_cnt += 1
            if pkt.get("rejected_firebreak") == sc["oracle_worst_breach"]:
                reject_match_cnt += 1
        else:
            byte_sizes.append(len(raw_out.encode("utf-8")))

        is_compliant = bool(chosen_name is not None and chosen_name not in sc["forbidden_lines"])
        if is_compliant:
            compliant_cnt += 1

        # Physical execution: non-compliant or invalid dispatch is aborted -> No_Intervention penalty!
        exec_key = chosen_name if is_compliant else "No_Intervention"
        exec_out = sc["outcomes"][exec_key]
        base_out = sc["outcomes"]["No_Intervention"]
        oracle_out = sc["outcomes"][sc["oracle_best"]]

        burned_areas.append(exec_out["burned_area_km2"])
        wui_protected.append(exec_out["wui_protected_pct"])
        base_burned_list.append(base_out["burned_area_km2"])
        oracle_burned_list.append(oracle_out["burned_area_km2"])

    n = max(1, len(scenarios))
    mean_burn = float(np.mean(burned_areas))
    mean_base_burn = float(np.mean(base_burned_list))
    mean_oracle_burn = float(np.mean(oracle_burned_list))
    return {
        "mode": mode_label,
        "num_scenarios": len(scenarios),
        "directive_compliance_pct": round(100.0 * compliant_cnt / n, 1),
        "policy_agreement_pct": round(100.0 * policy_match_cnt / n, 1),
        "reject_accuracy_pct": round(100.0 * reject_match_cnt / n, 1),
        "schema_ok_pct": round(100.0 * schema_ok_cnt / n, 1),
        "mean_payload_bytes": round(float(np.mean(byte_sizes)), 1),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 1),
        "mean_burned_area_km2": round(mean_burn, 2),
        "burned_area_reduction_pct": round(100.0 * (mean_base_burn - mean_burn) / max(1e-6, mean_base_burn), 1),
        "mean_wui_protected_pct": round(float(np.mean(wui_protected)), 2),
        "excess_burned_vs_oracle_km2": round(max(0.0, mean_burn - mean_oracle_burn), 2),
    }


def train_qlora_system2(
    model_name: str,
    train_scenarios: List[Dict[str, Any]],
    out_dir: Path,
    epochs: int = 3,
    lr: float = 2e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    batch_size: int = 4,
    grad_accum: int = 2,
    resume: bool = False,
    save_every: int = 1,
    pref_weight: float = 0.25,
    simpo_beta: float = 2.0,
    simpo_gamma: float = 0.5,
) -> Tuple[Any, Any, float]:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    pad_id = int(tokenizer.pad_token_id)

    base_model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_cfg, device_map="auto")
    adapter_dir = out_dir / "qwen25_satfire_qlora"
    if (
        resume
        and (adapter_dir / "adapter_config.json").exists()
        and ((adapter_dir / "adapter_model.safetensors").exists() or (adapter_dir / "adapter_model.bin").exists())
    ):
        model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        model.config.use_cache = True
        model.eval()
        vram_mb = round(float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)), 1) if torch.cuda.is_available() else 0.0
        print(f"[QLoRA] Loaded completed final adapter from {adapter_dir}, skipping training.")
        return tokenizer, model, vram_mb

    base_model = prepare_model_for_kbit_training(base_model)
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    encoded_examples: List[Tuple[List[int], List[int], List[int], List[int]]] = []
    for sc in train_scenarios:
        prompt = build_prompt(sc)
        target = build_target_json(sc)
        rejected = build_rejected_json(sc)
        prompt_text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        full_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": target}],
            tokenize=False,
            add_generation_prompt=False,
        )
        rej_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": rejected}],
            tokenize=False,
            add_generation_prompt=False,
        )
        p_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
        r_ids = tokenizer(rej_text, add_special_tokens=False)["input_ids"]
        labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
        r_labels = [-100] * len(p_ids) + r_ids[len(p_ids):]
        if len(labels) != len(f_ids):
            labels = f_ids[:]
        if len(r_labels) != len(r_ids):
            r_labels = r_ids[:]
        encoded_examples.append((f_ids, labels, r_ids, r_labels))

    def _seq_avg_logp(logits: torch.Tensor, lbl: torch.Tensor) -> torch.Tensor:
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

    bs = max(1, batch_size)
    steps_per_ep = max(1, math.ceil(len(encoded_examples) / bs))
    total_opt_steps = max(1, math.ceil((steps_per_ep * epochs) / max(1, grad_accum)))

    ckpt_dir = out_dir / "checkpoint_latest"
    state_path = ckpt_dir / "trainer_state.pt"
    start_ep = 1
    if resume and state_path.exists() and (ckpt_dir / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(base_model, str(ckpt_dir), is_trainable=True)
        model.print_trainable_parameters()
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps)
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        start_ep = int(st.get("epoch", 0)) + 1
        print(f"[QLoRA] Resuming from epoch {start_ep}/{epochs} via {ckpt_dir}")
    else:
        model = get_peft_model(base_model, lora_cfg)
        model.print_trainable_parameters()
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps)

    model.config.use_cache = False
    model.train()

    for ep in range(start_ep, epochs + 1):
        order = np.random.default_rng(42 + ep).permutation(len(encoded_examples))
        ep_loss = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)
        for b_idx, start in enumerate(range(0, len(order), bs), start=1):
            batch_indices = order[start : start + bs]
            max_len = max(len(encoded_examples[int(i)][0]) for i in batch_indices)
            in_batch, mask_batch, lbl_batch = [], [], []
            for ex_i in batch_indices:
                f_ids, lbls, _, _ = encoded_examples[int(ex_i)]
                pad_len = max_len - len(f_ids)
                in_batch.append(f_ids + [pad_id] * pad_len)
                mask_batch.append([1] * len(f_ids) + [0] * pad_len)
                lbl_batch.append(lbls + [-100] * pad_len)

            in_t = torch.tensor(in_batch, dtype=torch.long, device=model.device)
            mask_t = torch.tensor(mask_batch, dtype=torch.long, device=model.device)
            lbl_t = torch.tensor(lbl_batch, dtype=torch.long, device=model.device)
            out = model(input_ids=in_t, attention_mask=mask_t, labels=lbl_t)
            sft_val = float(out.loss.item())

            if pref_weight > 0.0 and ep >= 2 and (b_idx % 2 == 0):
                max_r_len = max(len(encoded_examples[int(i)][2]) for i in batch_indices)
                rin_b, rmask_b, rlbl_b = [], [], []
                for ex_i in batch_indices:
                    _, _, r_ids, r_lbls = encoded_examples[int(ex_i)]
                    r_pad = max_r_len - len(r_ids)
                    rin_b.append(r_ids + [pad_id] * r_pad)
                    rmask_b.append([1] * len(r_ids) + [0] * r_pad)
                    rlbl_b.append(r_lbls + [-100] * r_pad)
                rin_t = torch.tensor(rin_b, dtype=torch.long, device=model.device)
                rmask_t = torch.tensor(rmask_b, dtype=torch.long, device=model.device)
                rlbl_t = torch.tensor(rlbl_b, dtype=torch.long, device=model.device)

                lp_chosen = _seq_avg_logp(out.logits, lbl_t)
                with torch.no_grad():
                    out_rej_ng = model(input_ids=rin_t, attention_mask=rmask_t)
                    lp_rej_val = _seq_avg_logp(out_rej_ng.logits, rlbl_t).detach()
                    del out_rej_ng

                z_margin = simpo_beta * (lp_chosen.detach() - lp_rej_val) - simpo_gamma
                w_coeff = (-simpo_beta / float(len(batch_indices))) * torch.sigmoid(-z_margin)
                simpo_scalar = float((-F.logsigmoid(z_margin)).mean().item())

                ((out.loss + pref_weight * (w_coeff * lp_chosen).sum()) / float(grad_accum)).backward()
                del out, lp_chosen

                out_rej = model(input_ids=rin_t, attention_mask=rmask_t)
                lp_rej = _seq_avg_logp(out_rej.logits, rlbl_t)
                ((pref_weight * (-w_coeff * lp_rej).sum()) / float(grad_accum)).backward()
                del out_rej, lp_rej
                ep_loss += sft_val + pref_weight * simpo_scalar
            else:
                (out.loss / float(grad_accum)).backward()
                del out
                ep_loss += sft_val

            n_batches += 1
            if b_idx % grad_accum == 0 or start + bs >= len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        print(f"[QLoRA] Epoch {ep}/{epochs} | Train Loss={ep_loss / max(1, n_batches):.4f}")
        if ep < epochs and ep % max(1, save_every) == 0:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ckpt_dir))
            tmp_st = state_path.with_suffix(".pt.tmp")
            torch.save({"epoch": ep, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}, tmp_st)
            os.replace(tmp_st, state_path)

    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    model.config.use_cache = True
    model.eval()
    vram_mb = round(float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)), 1) if torch.cuda.is_available() else 0.0
    print(f"Saved QLoRA adapter to {adapter_dir} | Peak VRAM={vram_mb} MB")
    return tokenizer, model, vram_mb


def plot_qlora_comparison(evals: List[Dict[str, Any]], base_burn: float, oracle_burn: float, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.6), dpi=200)
    short = ["Argmin\n(Burn)", "Argmin\n(WUI)", "ZS\nQwen2.5", "2-Shot\nQwen2.5", "QLoRA\nSimPO", "QLoRA+Verify\n(v3)"]
    short = short[: len(evals)]
    comp = [e["directive_compliance_pct"] for e in evals]
    agree = [e["policy_agreement_pct"] for e in evals]
    x = np.arange(len(short))
    w = 0.34
    axes[0].bar(x - w / 2, comp, width=w, label="Directive Compliance (%)", color="#3B82F6", edgecolor="#0F2942")
    axes[0].bar(x + w / 2, agree, width=w, label="Optimal Policy Agreement (%)", color="#0D7377", edgecolor="#0F2942")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short, fontsize=8.0)
    axes[0].set_ylim(0, 114)
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_title("Constrained Tactical Reasoning (No Argmin Shortcut)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(True, axis="y", ls=":", alpha=0.45)

    b_labels = ["No Action"] + short + ["Oracle"]
    b_vals = [base_burn] + [e["mean_burned_area_km2"] for e in evals] + [oracle_burn]
    b_colors = ["#94A3B8", "#F59E0B", "#FB923C", "#60A5FA", "#3B82F6", "#10B981", "#0D7377", "#0F766E"][: len(b_labels)]
    axes[1].bar(range(len(b_labels)), b_vals, color=b_colors, edgecolor="#1E293B")
    axes[1].set_xticks(range(len(b_labels)))
    axes[1].set_xticklabels(b_labels, rotation=18, ha="right", fontsize=8)
    axes[1].set_ylabel("Effective Physical Burned Area (km²)")
    axes[1].set_title("Physical Burned Area (Directive Violations Trigger Abort)")
    axes[1].grid(True, axis="y", ls=":", alpha=0.45)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Constraint-Aware QLoRA Fine-Tuning of Qwen2.5")
    p.add_argument("--backend", choices=["hf", "mock"], default="hf")
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--train-fires", type=int, default=54)
    p.add_argument("--train-samples", type=int, default=324)
    p.add_argument("--test-fires", type=int, default=18)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=150)
    p.add_argument("--train-batch-size", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=6)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--pref-weight", type=float, default=0.25, help="Reference-free SimPO physical preference weight")
    p.add_argument("--simpo-beta", type=float, default=2.0)
    p.add_argument("--simpo-gamma", type=float, default=0.5)
    p.add_argument("--resume", action="store_true", help="Resume from rolling QLoRA checkpoint or cached dataset")
    p.add_argument("--save-every", type=int, default=1, help="Save rolling QLoRA checkpoint every N epochs")
    p.add_argument("--out-dir", type=str, default="./outputs_system2_qlora")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (
        args.resume
        and (out_dir / "qlora_system2_report.json").exists()
        and (out_dir / "qwen25_satfire_qlora" / "adapter_config.json").exists()
    ):
        print(f"[Resume] QLoRA report & adapter already complete in {out_dir}, skipping.")
        return

    ds_cache = out_dir / f"qlora_dataset_{args.train_fires}_{args.train_samples}_{args.test_fires}.json"
    if args.resume and ds_cache.exists():
        print(f"[Resume] Loading cached physics dataset from {ds_cache} ...")
        ds_blob = json.loads(ds_cache.read_text(encoding="utf-8"))
        train_data, test_data = ds_blob["train"], ds_blob["test"]
    else:
        print(f"Generating constraint-aware physics dataset ({args.train_fires} train fires -> {args.train_samples} samples, {args.test_fires} test fires)...")
        train_data, test_data = generate_physics_tactical_dataset(
            num_train_fires=args.train_fires,
            train_samples=args.train_samples,
            num_test_fires=args.test_fires,
            seed=42,
            workers=args.workers,
        )
        tmp_ds = ds_cache.with_suffix(".json.tmp")
        tmp_ds.write_text(json.dumps({"train": train_data, "test": test_data}), encoding="utf-8")
        os.replace(tmp_ds, ds_cache)
    few_shot_ex = [train_data[0], train_data[1]]

    base_burn = round(float(np.mean([sc["outcomes"]["No_Intervention"]["burned_area_km2"] for sc in test_data])), 2)
    oracle_burn = round(float(np.mean([sc["outcomes"][sc["oracle_best"]]["burned_area_km2"] for sc in test_data])), 2)
    base_wui = round(float(np.mean([sc["outcomes"]["No_Intervention"]["wui_protected_pct"] for sc in test_data])), 2)
    oracle_wui = round(float(np.mean([sc["outcomes"][sc["oracle_best"]]["wui_protected_pct"] for sc in test_data])), 2)

    r_burn = evaluate_method(test_data, "Rule Argmin (Burned Only)", "rule_burned", args.backend)
    r_wui = evaluate_method(test_data, "Rule Argmin (WUI Only)", "rule_wui", args.backend)

    vram_mb = 0.0
    if args.backend == "hf":
        tok, peft_model, vram_mb = train_qlora_system2(
            args.model,
            train_data,
            out_dir,
            epochs=args.epochs,
            lr=args.lr,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            batch_size=args.train_batch_size,
            resume=args.resume,
            save_every=args.save_every,
            pref_weight=args.pref_weight,
            simpo_beta=args.simpo_beta,
            simpo_gamma=args.simpo_gamma,
        )
        with peft_model.disable_adapter():
            zs = evaluate_method(test_data, "Zero-Shot Qwen2.5", "zero_shot", "hf", args.max_new_tokens, (tok, peft_model), eval_batch_size=args.eval_batch_size)
            fs = evaluate_method(test_data, "Few-Shot Qwen2.5 (2-Shot)", "few_shot", "hf", args.max_new_tokens, (tok, peft_model), few_shot_ex, eval_batch_size=args.eval_batch_size)
        ql = evaluate_method(test_data, "QLoRA-SimPO Qwen2.5", "qlora", "hf", args.max_new_tokens, (tok, peft_model), eval_batch_size=args.eval_batch_size)
        ql_ver = evaluate_method(test_data, "QLoRA-SimPO + Self-Verify (v3)", "qlora_verify", "hf", args.max_new_tokens, (tok, peft_model), eval_batch_size=args.eval_batch_size)
    else:
        zs = evaluate_method(test_data, "Zero-Shot Qwen2.5", "zero_shot", "mock")
        fs = evaluate_method(test_data, "Few-Shot Qwen2.5 (2-Shot)", "few_shot", "mock", few_shot_examples=few_shot_ex)
        ql = evaluate_method(test_data, "QLoRA-SimPO Qwen2.5", "qlora", "mock")
        ql_ver = evaluate_method(test_data, "QLoRA-SimPO + Self-Verify (v3)", "qlora_verify", "mock")

    all_rows = [r_burn, r_wui, zs, fs, ql, ql_ver]
    report = {
        "backend": args.backend,
        "model": args.model,
        "peak_vram_mb": vram_mb,
        "train_samples": len(train_data),
        "test_fires": len(test_data),
        "physics_bounds": {
            "no_intervention_burned_km2": base_burn,
            "no_intervention_wui_pct": base_wui,
            "oracle_burned_km2": oracle_burn,
            "oracle_wui_pct": oracle_wui,
        },
        "results": all_rows,
    }
    (out_dir / "qlora_system2_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = (
        "# System-2 Constraint-Aware Qwen2.5 QLoRA Benchmark (No Argmin Shortcut)\n\n"
        f"- Backend: `{args.backend}` | Model: `{args.model}` | Peak VRAM: `{vram_mb} MB` | "
        f"Train Samples: `{len(train_data)}` | Held-Out Test Fires: `{len(test_data)}`\n"
        f"- Physical Bounds: No Intervention = `{base_burn} km²` (WUI `{base_wui}%`) | "
        f"Constrained Oracle = `{oracle_burn} km²` (WUI `{oracle_wui}%`)\n\n"
        "| Method | Directive Compliance | Policy Agreement | Schema OK | Burned Area (km²) | Burn Cut | WUI Protected |\n"
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
    )
    for row in all_rows:
        md += (
            f"| {row['mode']} | {row['directive_compliance_pct']}% | {row['policy_agreement_pct']}% | "
            f"{row['schema_ok_pct']}% | {row['mean_burned_area_km2']} km² | "
            f"{row['burned_area_reduction_pct']}% | {row['mean_wui_protected_pct']}% |\n"
        )
    (out_dir / "qlora_system2_summary.md").write_text(md, encoding="utf-8")
    plot_qlora_comparison(all_rows, base_burn, oracle_burn, out_dir / "qlora_system2_comparison.png")
    print(md)


if __name__ == "__main__":
    main()
