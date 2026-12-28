"""System 2 Event-Driven Edge LLM Multi-Agent for Lake Taihu HAB Intake Defense."""

from __future__ import annotations

import json
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

from .satellite_sensor import HABSatelliteObservation
from .taihu_lake_sim import HABInterventionAction
from .world_model import CounterfactualHABPlan, EdgeHABWorldModel


class LocalEdgeSLMBackend:
    model_name = "qwen2.5-1.5b-int4-sim"
    vram_gb = 1.45

    def generate(self, system_role: str, prompt: str) -> Tuple[str, float]:
        t0 = time.perf_counter()
        if "BloomPerceptionAgent" in system_role:
            text = (
                "SAR wind dropped below mixing threshold while hidden subsurface Microcystis B_sub "
                "remains high offshore; rapid buoyancy surfacing toward NE intakes imminent."
            )
        elif "IntakeDefensePlannerAgent" in system_role:
            text = (
                "Selected Targeted Pre-Surfacing Skimming + Yangtze-Taihu Flushing over Blind Lakewide Shutdown "
                "to protect municipal intakes with minimal ecological/economic cost."
            )
        else:
            text = "Issued <2KB SATHAB_TACTICAL_ALERT_V1 with skimmer corridor & flushing gate dispatch."
        latency_ms = max(12.0, (time.perf_counter() - t0) * 1000.0 + 36.0)
        return text, latency_ms


class OllamaEdgeLLMBackend:
    def __init__(self, model_name: str = "qwen2.5:1.5b", base_url: str = "http://127.0.0.1:11434"):
        self.model_name = model_name
        self.base_url = base_url
        self.vram_gb = 1.55

    def generate(self, system_role: str, prompt: str) -> Tuple[str, float]:
        t0 = time.perf_counter()
        payload = json.dumps(
            {
                "model": self.model_name,
                "prompt": f"{system_role}\n{prompt}\nReply concisely in <= 35 words.",
                "stream": False,
                "options": {"num_predict": 64, "temperature": 0.1},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                text = str(data.get("response", "")).strip()
        except Exception:
            text = f"[{self.model_name} fallback] Verified pre-surfacing intake defense & flushing."
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return text, latency_ms


class BloomPerceptionAgent:
    def analyze(self, wm_state: Dict, backend) -> Tuple[str, float]:
        prompt = (
            f"Step={wm_state['step']} SAR_wind={wm_state['sar_wind_speed_ms']:.1f}m/s, "
            f"WST={wm_state['mean_wst_c']:.1f}C, subsurface_B={wm_state['est_sub_km2']:.2f}km2, "
            f"surface_FAI={wm_state['est_surf_km2']:.2f}km2."
        )
        return backend.generate("BloomPerceptionAgent", prompt)


class IntakeDefensePlannerAgent:
    def choose_plan(self, plans: List[CounterfactualHABPlan], backend) -> Tuple[CounterfactualHABPlan, str, float]:
        best = plans[0]
        prompt = (
            f"Best={best.plan_name} net={best.expected_net_protection_pct:.1f}% "
            f"(loss={best.expected_intake_loss_pct:.1f}%, eco={best.expected_eco_cost_pct:.1f}%)."
        )
        msg, ms = backend.generate("IntakeDefensePlannerAgent", prompt)
        return best, msg, ms


class DownlinkWaterCommanderAgent:
    def build_packet(
        self,
        wm_state: Dict,
        plan: CounterfactualHABPlan,
        perception_note: str,
        planner_note: str,
        backend,
    ) -> Tuple[Dict, float]:
        _, ms = backend.generate("DownlinkWaterCommanderAgent", plan.plan_name)
        r0, c0, r1, c1 = wm_state["bloom_bbox"]
        packet = {
            "schema": "SATHAB_TACTICAL_ALERT_V1",
            "step": wm_state["step"],
            "hour": wm_state["step"] * 6,
            "basin": "Lake Taihu (Meiliang & Gonghu Intakes)",
            "sar_wind_speed_ms": round(wm_state["sar_wind_speed_ms"], 2),
            "est_subsurface_bloom_km2": round(wm_state["est_sub_km2"], 2),
            "est_surface_fai_km2": round(wm_state["est_surf_km2"], 2),
            "bloom_bbox_rc": [r0, c0, r1, c1],
            "recommended_mode": plan.mode,
            "diversion_flushing": plan.diversion_flushing,
            "expected_net_protection_pct": plan.expected_net_protection_pct,
            "expected_eco_cost_pct": plan.expected_eco_cost_pct,
            "agent_summary": f"{perception_note} | {planner_note}",
        }
        return packet, ms


class OnBoardDualBrainHABSatellite:
    def __init__(self, world_model: EdgeHABWorldModel, llm_backend=None, surprise_threshold: float = 2.1):
        self.wm = world_model
        self.backend = llm_backend or LocalEdgeSLMBackend()
        self.surprise_threshold = surprise_threshold
        self.perception_agent = BloomPerceptionAgent()
        self.planner_agent = IntakeDefensePlannerAgent()
        self.commander_agent = DownlinkWaterCommanderAgent()
        self.packets: List[Dict] = []
        self.deployed_once = False

    def process_satellite_frame(self, obs: HABSatelliteObservation) -> Dict:
        wm_state = self.wm.update(obs)
        surprise = wm_state["surprise_score"]
        woke_sys2 = surprise >= self.surprise_threshold

        new_action: Optional[HABInterventionAction] = None
        llm_total_ms = 0.0
        trigger_reason = "Wind-mixed or mitigated (System 2 sleeping)"
        downlink_bytes = 64

        if woke_sys2:
            trigger_reason = (
                "Sudden wind drop + subsurface Microcystis stratification"
                if not self.deployed_once
                else "Residual intake-corridor scum surge"
            )
            p_note, ms1 = self.perception_agent.analyze(wm_state, self.backend)
            plans = self.wm.plan_counterfactual_intervention(wm_state, obs, skimmer_budget=240)
            best_plan, s_note, ms2 = self.planner_agent.choose_plan(plans, self.backend)
            packet, ms3 = self.commander_agent.build_packet(wm_state, best_plan, p_note, s_note, self.backend)
            llm_total_ms = ms1 + ms2 + ms3

            downlink_bytes = len(json.dumps(packet, ensure_ascii=False).encode("utf-8"))
            self.packets.append(packet)

            if best_plan.mode != "none":
                new_action = HABInterventionAction(
                    name=f"{best_plan.plan_name}_step{obs.step}",
                    mode=best_plan.mode,
                    target_mask=best_plan.target_mask,
                    diversion_flushing=best_plan.diversion_flushing,
                    issued_step=obs.step,
                    lead_time_steps=1,
                    rationale=best_plan.rationale,
                )
                self.wm.register_intervention(best_plan.mode, best_plan.target_mask, best_plan.diversion_flushing)
                self.deployed_once = True

        return {
            "step": obs.step,
            "est_sub_km2": wm_state["est_sub_km2"],
            "est_surf_km2": wm_state["est_surf_km2"],
            "sar_wind_speed_ms": wm_state["sar_wind_speed_ms"],
            "surprise_score": surprise,
            "woke_system2": woke_sys2,
            "trigger_reason": trigger_reason,
            "llm_total_ms": llm_total_ms,
            "raw_frame_bytes": obs.raw_frame_bytes,
            "downlink_bytes": downlink_bytes,
            "new_action": new_action,
        }
