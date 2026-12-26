"""System 2: Event-driven 1.5B-3B INT4 Edge LLM Multi-Agent for Cascade-Breaking Dispatch."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple

from .noto_sim import GeoInterventionAction
from .satellite_sensor import GeoSatelliteObservation
from .world_model import CascadePlanEvaluation, EdgeGeoCascadeWorldModel


class EdgeLLMBackend(Protocol):
    model_name: str
    vram_gb: float

    def reason(self, system_prompt: str, user_payload: Dict[str, Any]) -> Dict[str, Any]:
        ...


@dataclass
class LocalEdgeSLMBackend:
    """Zero-dependency INT4 Edge SLM backend modeling Qwen2.5-1.5B-Instruct-INT4 on Jetson Orin NX."""

    model_name: str = "Qwen2.5-1.5B-Instruct-INT4 (Simulated Orin NX)"
    vram_gb: float = 1.85
    tokens_per_sec: float = 46.0

    def reason(self, system_prompt: str, user_payload: Dict[str, Any]) -> Dict[str, Any]:
        prompt_tokens = max(130, len(json.dumps(user_payload)) // 4 + 65)
        completion_tokens = 118
        est_jetson_ms = (completion_tokens / self.tokens_per_sec) * 1000.0
        role = user_payload.get("agent_role", "planner")
        if role == "perception":
            fs_r = user_payload.get("est_fs_r249", 1.2)
            fs_d = user_payload.get("est_fs_detour", 1.8)
            lake = user_payload.get("est_lake_m", 14.0)
            summary = (
                f"Snow-filtered S_t={user_payload.get('surprise_score', 0):.2f}: latent Route249 FS={fs_r:.2f} "
                f"(critical collapse trap) vs Detour FS={fs_d:.2f} (stable); barrier lake={lake:.1f}m/21.5m breach."
            )
        elif role == "planner":
            top = user_payload.get("top_plan", {})
            rej = user_payload.get("rejected_plan", {})
            summary = (
                f"Selected '{top.get('plan_name')}' (protection={top.get('expected_protection_pct', 0):.1f}%, "
                f"breach_risk={top.get('breach_risk_pct', 0):.1f}%, trap_risk={top.get('trap_risk_pct', 0):.1f}%). "
                f"Rejected '{rej.get('plan_name')}' due to {rej.get('trap_risk_pct', 0):.0f}% aftershock trap & "
                f"{rej.get('breach_risk_pct', 0):.0f}% dam breach risk."
            )
        else:
            summary = user_payload.get("causal_summary", "Cascade-breaking tactical alert compressed.")

        return {
            "summary": summary,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "est_jetson_ms": est_jetson_ms,
        }


@dataclass
class OllamaEdgeLLMBackend:
    """Optional live local Edge LLM via Ollama HTTP API."""

    model_name: str = "qwen2.5:1.5b"
    endpoint: str = "http://127.0.0.1:11434/api/generate"
    vram_gb: float = 1.90
    timeout_sec: float = 8.0
    _fallback: LocalEdgeSLMBackend = field(default_factory=LocalEdgeSLMBackend)

    def reason(self, system_prompt: str, user_payload: Dict[str, Any]) -> Dict[str, Any]:
        body = {
            "model": self.model_name,
            "prompt": f"{system_prompt}\nInput JSON:\n{json.dumps(user_payload)}\nRespond in 1 concise sentence.",
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": 95},
        }
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                text = str(data.get("response", "")).strip()
                return {
                    "summary": text or self._fallback.reason(system_prompt, user_payload)["summary"],
                    "prompt_tokens": int(data.get("prompt_eval_count", 160)),
                    "completion_tokens": int(data.get("eval_count", 90)),
                    "est_jetson_ms": float(data.get("eval_duration", 1_500_000_000)) / 1e6,
                }
        except (urllib.error.URLError, TimeoutError, ValueError):
            fb = self._fallback.reason(system_prompt, user_payload)
            fb["fallback_used"] = True
            return fb


class GeoPerceptionAgent:
    """Agent 1: Diagnoses hidden InSAR FS_t drops & snow-filtered coherence shocks."""

    def __init__(self, llm: EdgeLLMBackend) -> None:
        self.llm = llm

    def assess(self, step: int, diag: Dict[str, float], trigger_reason: str) -> Dict[str, Any]:
        payload = {"agent_role": "perception", "step": step, "trigger_reason": trigger_reason, **diag}
        res = self.llm.reason(
            "You are an on-board satellite geotechnical perception agent. Summarize slope FS and lake risk.",
            payload,
        )
        return {
            "step": step,
            "trigger_reason": trigger_reason,
            **diag,
            "assessment_text": res["summary"],
            "est_jetson_ms": res["est_jetson_ms"],
        }


class CascadePlannerAgent:
    """Agent 2: Evaluates phased engineering sequences to break landslide-dam & lifeline cascades."""

    def __init__(self, llm: EdgeLLMBackend) -> None:
        self.llm = llm

    def propose_plans(self, current_step: int) -> List[Tuple[str, GeoInterventionAction, Optional[GeoInterventionAction]]]:
        act_spillway = GeoInterventionAction("Excavate_Spillway", "EXCAVATE_SPILLWAY", current_step, 3)
        act_r249 = GeoInterventionAction("Clear_Route249_Shortcut", "CLEAR_ROUTE249", current_step, 2)
        act_detour = GeoInterventionAction("Clear_Inland_Detour", "CLEAR_INLAND_DETOUR", current_step, 3)
        return [
            ("Greedy_Route249_Then_Spillway", act_r249, act_spillway),
            ("Detour_Only_No_Spillway", act_detour, None),
            ("Spillway_Only_No_Road", act_spillway, None),
            ("Optimal_Spillway_Then_SafeDetour", act_spillway, act_detour),
        ]

    def plan(self, wm: EdgeGeoCascadeWorldModel, current_step: int) -> Dict[str, Any]:
        plans = self.propose_plans(current_step)
        evals, wm_ms = wm.plan_cascade_intervention(plans, horizon=10)
        best = evals[0]
        riskiest = max(evals, key=lambda e: e.secondary_collapse_trap_risk_pct + e.breach_risk_pct)

        payload = {
            "agent_role": "planner",
            "top_plan": {
                "plan_name": best.plan_name,
                "expected_protection_pct": best.expected_protection_pct,
                "breach_risk_pct": best.breach_risk_pct,
                "trap_risk_pct": best.secondary_collapse_trap_risk_pct,
            },
            "rejected_plan": {
                "plan_name": riskiest.plan_name,
                "breach_risk_pct": riskiest.breach_risk_pct,
                "trap_risk_pct": riskiest.secondary_collapse_trap_risk_pct,
            },
        }
        res = self.llm.reason(
            "You are an on-board cascade-breaking planner. Explain phased engineering choice.",
            payload,
        )
        return {
            "chosen_eval": best,
            "all_evals": evals,
            "wm_plan_ms": wm_ms,
            "llm_plan_ms": res["est_jetson_ms"],
            "planner_rationale": res["summary"],
        }


class DownlinkRescueCommanderAgent:
    """Agent 3: Compresses phased engineering dispatch & No-Go cliff warnings into <2 KB JSON."""

    def __init__(self, llm: EdgeLLMBackend) -> None:
        self.llm = llm

    def build_packet(
        self,
        step: int,
        assessment: Dict[str, Any],
        plan_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        best: CascadePlanEvaluation = plan_result["chosen_eval"]
        packet = {
            "packet_type": "SATSLIDE_TACTICAL_ALERT_V1",
            "step": step,
            "time_hr": step * 3,
            "trigger_reason": assessment["trigger_reason"],
            "snow_filtered_surprise_St": round(assessment["surprise_score"], 3),
            "latent_geotech_state": {
                "est_fs_route249_slope": round(assessment["est_fs_r249"], 2),
                "est_fs_inland_detour": round(assessment["est_fs_detour"], 2),
                "est_barrier_lake_m": round(assessment["est_lake_m"], 2),
                "breach_threshold_m": 21.5,
            },
            "phased_engineering_dispatch": {
                "plan_name": best.plan_name,
                "phase1_task": best.first_action.target_task,
                "phase2_task": best.second_action.target_task if best.second_action else "NONE",
                "no_go_hazard_corridor": "NATIONAL_ROUTE_249_COASTAL_CLIFF",
            },
            "counterfactual_metrics": {
                "expected_protection_pct": round(best.expected_protection_pct, 1),
                "dam_breach_risk_pct": round(best.breach_risk_pct, 1),
                "crew_collapse_trap_risk_pct": round(best.secondary_collapse_trap_risk_pct, 1),
            },
            "causal_rationale": plan_result["planner_rationale"],
        }
        serialized = json.dumps(packet, ensure_ascii=True)
        packet["payload_bytes"] = len(serialized.encode("utf-8"))
        return packet


class OnBoardDualBrainGeoSatellite:
    """Coordinates System 1 (always-on Geo World Model) and System 2 (event-driven Edge LLM)."""

    def __init__(
        self,
        world_model: EdgeGeoCascadeWorldModel,
        llm_backend: Optional[EdgeLLMBackend] = None,
        surprise_threshold: float = 1.40,
    ) -> None:
        self.wm = world_model
        self.llm = llm_backend or LocalEdgeSLMBackend()
        self.surprise_threshold = surprise_threshold

        self.perception_agent = GeoPerceptionAgent(self.llm)
        self.planner_agent = CascadePlannerAgent(self.llm)
        self.downlink_agent = DownlinkRescueCommanderAgent(self.llm)

        self.queued_second_action: Optional[GeoInterventionAction] = None
        self.packets: List[Dict[str, Any]] = []
        self.wake_steps: List[int] = []

    def process_satellite_frame(
        self,
        obs: GeoSatelliteObservation,
        current_task: Optional[GeoInterventionAction],
        task_progress: int,
    ) -> Dict[str, Any]:
        if obs.step > 0:
            self.wm.predict_prior_step(current_task, task_progress)

        diag = self.wm.assimilate_and_compute_surprise(obs)
        trigger_reason: Optional[str] = None
        if obs.step == 0:
            trigger_reason = "POST_QUAKE_INITIAL_TRIAGE"
        elif diag["surprise_score"] > self.surprise_threshold:
            trigger_reason = (
                "MAJOR_AFTERSHOCK_AND_CREEP_SURPRISE"
                if obs.seismic_pga_g >= 0.22
                else "INSAR_CREEP_OR_LAKE_SURPRISE"
            )

        woke_system2 = trigger_reason is not None
        downlink_bytes = 0
        packet: Optional[Dict[str, Any]] = None
        wm_plan_ms = 0.0
        llm_total_ms = 0.0
        new_dispatch: Optional[GeoInterventionAction] = None

        if woke_system2 and trigger_reason is not None:
            self.wake_steps.append(obs.step)
            assessment = self.perception_agent.assess(obs.step, diag, trigger_reason)
            plan_res = self.planner_agent.plan(self.wm, current_step=obs.step)
            best: CascadePlanEvaluation = plan_res["chosen_eval"]
            new_dispatch = best.first_action
            self.queued_second_action = best.second_action

            packet = self.downlink_agent.build_packet(obs.step, assessment, plan_res)
            self.packets.append(packet)
            downlink_bytes = int(packet["payload_bytes"])
            wm_plan_ms = float(plan_res["wm_plan_ms"])
            llm_total_ms = float(assessment["est_jetson_ms"] + plan_res["llm_plan_ms"])

        return {
            "step": obs.step,
            "surprise_score": diag["surprise_score"],
            "est_fs_r249": diag["est_fs_r249"],
            "est_fs_detour": diag["est_fs_detour"],
            "est_lake_m": diag["est_lake_m"],
            "raw_coherence_drop": diag["raw_coherence_drop"],
            "snow_filtered_decorr": diag["snow_filtered_decorr"],
            "woke_system2": woke_system2,
            "trigger_reason": trigger_reason,
            "new_dispatch": new_dispatch,
            "raw_frame_bytes": obs.raw_frame_bytes,
            "downlink_bytes": downlink_bytes,
            "wm_plan_ms": wm_plan_ms,
            "llm_total_ms": llm_total_ms,
            "packet": packet,
        }
