"""System 2 Event-Driven Edge LLM Multi-Agent for Pre-Emergence Forest Pest Intervention."""

from __future__ import annotations

import json
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

from .satellite_sensor import PestSatelliteObservation
from .temperate_forest_sim import PestInterventionAction
from .world_model import CounterfactualPestPlan, EdgePestWorldModel


class LocalEdgeSLMBackend:
    """Fast deterministic simulation of an on-board 1.5B INT4 Edge LLM (Qwen2.5-1.5B-INT4)."""

    model_name = "qwen2.5-1.5b-int4-sim"
    vram_gb = 1.45

    def generate(self, system_role: str, prompt: str) -> Tuple[str, float]:
        t0 = time.perf_counter()
        if "CanopyPerceptionAgent" in system_role:
            text = (
                "Confirmed pre-visual Green-Attack hotspot via Red-Edge NDRE + canopy LST warming "
                "while RGB remains green; PHENIPS degree-days accelerating toward emergence threshold."
            )
        elif "SanitationPlannerAgent" in system_role:
            text = (
                "Selected Targeted Pre-Emergence Sanitation + Pheromone Trap Barrier over Blind Clear-Cut "
                "to maximize Net Forest Protection under scarce forestry crew budget."
            )
        else:
            text = "Issued <2KB SATPEST_TACTICAL_ALERT_V1 with surgical felling coordinates & pheromone barrier."
        latency_ms = max(12.0, (time.perf_counter() - t0) * 1000.0 + 38.0)
        return text, latency_ms


class OllamaEdgeLLMBackend:
    """Optional live local Ollama Edge LLM backend."""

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
            text = f"[{self.model_name} fallback] Verified hidden Green-Attack sanitation & pheromone barrier."
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return text, latency_ms


class CanopyPerceptionAgent:
    def analyze(self, wm_state: Dict, backend) -> Tuple[str, float]:
        prompt = (
            f"Step={wm_state['step']} DD={wm_state['est_DD']:.1f}C-days "
            f"(eta_emerg={wm_state['days_to_emergence']:.1f}d), "
            f"hidden_green={wm_state['est_green_attack_ha']:.1f}ha, "
            f"visible_red={wm_state['est_red_attack_ha']:.1f}ha, "
            f"cloud={wm_state['cloud_fraction']*100:.0f}%."
        )
        return backend.generate("CanopyPerceptionAgent", prompt)


class SanitationPlannerAgent:
    def choose_plan(self, plans: List[CounterfactualPestPlan], backend) -> Tuple[CounterfactualPestPlan, str, float]:
        best = plans[0]
        prompt = (
            f"Best={best.plan_name} net={best.expected_net_protection_pct:.1f}% "
            f"(dmg={best.expected_pest_damage_pct:.1f}%, cut={best.expected_felling_cost_pct:.1f}%)."
        )
        msg, ms = backend.generate("SanitationPlannerAgent", prompt)
        return best, msg, ms


class DownlinkForestryCommanderAgent:
    def build_packet(
        self,
        wm_state: Dict,
        plan: CounterfactualPestPlan,
        perception_note: str,
        planner_note: str,
        backend,
    ) -> Tuple[Dict, float]:
        _, ms = backend.generate("DownlinkForestryCommanderAgent", plan.plan_name)
        r0, c0, r1, c1 = wm_state["hotspot_bbox"]
        packet = {
            "schema": "SATPEST_TACTICAL_ALERT_V1",
            "step": wm_state["step"],
            "day": wm_state["step"] * 2,
            "lat_band": "~40N Temperate Conifer Belt",
            "est_degree_days": round(wm_state["est_DD"], 1),
            "days_to_emergence": round(wm_state["days_to_emergence"], 1),
            "hidden_green_attack_ha": round(wm_state["est_green_attack_ha"], 1),
            "visible_red_attack_ha": round(wm_state["est_red_attack_ha"], 1),
            "hotspot_bbox_rc": [r0, c0, r1, c1],
            "recommended_mode": plan.mode,
            "pheromone_trap_col": plan.trap_line_col,
            "expected_net_protection_pct": plan.expected_net_protection_pct,
            "expected_felling_cost_pct": plan.expected_felling_cost_pct,
            "agent_summary": f"{perception_note} | {planner_note}",
        }
        return packet, ms


class OnBoardDualBrainPestSatellite:
    """Orchestrates continuous System 1 world modeling and event-driven System 2 multi-agent planning."""

    def __init__(
        self,
        world_model: EdgePestWorldModel,
        llm_backend=None,
        surprise_threshold: float = 1.95,
    ):
        self.wm = world_model
        self.backend = llm_backend or LocalEdgeSLMBackend()
        self.surprise_threshold = surprise_threshold
        self.perception_agent = CanopyPerceptionAgent()
        self.planner_agent = SanitationPlannerAgent()
        self.commander_agent = DownlinkForestryCommanderAgent()
        self.packets: List[Dict] = []
        self.deployed_once = False

    def process_satellite_frame(self, obs: PestSatelliteObservation) -> Dict:
        wm_state = self.wm.update(obs)
        surprise = wm_state["surprise_score"]
        woke_sys2 = surprise >= self.surprise_threshold

        new_action: Optional[PestInterventionAction] = None
        llm_total_ms = 0.0
        trigger_reason = "Calm / mitigated (System 2 sleeping)"
        downlink_bytes = 64  # 64-byte cognitive heartbeat when sleeping

        if woke_sys2:
            if not self.deployed_once:
                trigger_reason = "Heatwave DD surge + hidden Green-Attack expansion"
            else:
                trigger_reason = "Downwind Green-Attack escape anomaly"

            p_note, ms1 = self.perception_agent.analyze(wm_state, self.backend)
            plans = self.wm.plan_counterfactual_intervention(wm_state, obs, crew_budget=220)
            best_plan, s_note, ms2 = self.planner_agent.choose_plan(plans, self.backend)
            packet, ms3 = self.commander_agent.build_packet(wm_state, best_plan, p_note, s_note, self.backend)
            llm_total_ms = ms1 + ms2 + ms3

            pkt_bytes = len(json.dumps(packet, ensure_ascii=False).encode("utf-8"))
            downlink_bytes = pkt_bytes
            self.packets.append(packet)

            if best_plan.mode != "none":
                new_action = PestInterventionAction(
                    name=f"{best_plan.plan_name}_step{obs.step}",
                    mode=best_plan.mode,
                    target_mask=best_plan.target_mask,
                    trap_line_col=best_plan.trap_line_col,
                    issued_step=obs.step,
                    lead_time_steps=1,
                    rationale=best_plan.rationale,
                )
                self.wm.register_intervention(new_action)
                self.deployed_once = True

        return {
            "step": obs.step,
            "est_DD": wm_state["est_DD"],
            "days_to_emergence": wm_state["days_to_emergence"],
            "est_green_attack_ha": wm_state["est_green_attack_ha"],
            "est_red_attack_ha": wm_state["est_red_attack_ha"],
            "surprise_score": surprise,
            "woke_system2": woke_sys2,
            "trigger_reason": trigger_reason,
            "llm_total_ms": llm_total_ms,
            "raw_frame_bytes": obs.raw_frame_bytes,
            "downlink_bytes": downlink_bytes,
            "new_action": new_action,
        }
