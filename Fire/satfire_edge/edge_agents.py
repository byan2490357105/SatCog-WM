"""System 2: Event-driven 1.5B-3B INT4 Edge LLM Multi-Agent orchestrator."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol

from .california_sim import FirebreakAction
from .satellite_sensor import SatelliteObservation
from .world_model import EdgeLatentWorldModel, PlanEvaluation


class EdgeLLMBackend(Protocol):
    """Protocol for pluggable on-board quantized SLMs (simulated INT4 or live Ollama)."""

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
        prompt_tokens = max(120, len(json.dumps(user_payload)) // 4 + 60)
        completion_tokens = 110
        est_jetson_ms = (completion_tokens / self.tokens_per_sec) * 1000.0
        role = user_payload.get("agent_role", "planner")
        if role == "perception":
            wind = user_payload.get("est_wind_mph", 35.0)
            surprise = user_payload.get("surprise_score", 0.0)
            smoke = user_payload.get("smoke_occlusion_pct", 0.0)
            summary = (
                f"Surprise S_t={surprise:.2f} confirms regime shift: wind escalated to "
                f"{wind:.0f} mph under {smoke:.1f}% smoke occlusion; SW WUI corridor at elevated spotting risk."
            )
        elif role == "planner":
            top = user_payload.get("top_candidate", {})
            rejected = user_payload.get("rejected_candidate", {})
            rej_name = rejected.get("name", "None")
            if rej_name == "None":
                summary = (
                    f"Selected '{top.get('name', 'N/A')}' (width={top.get('width_m', 0)}m, "
                    f"saved={top.get('wui_saved_pct', 0):.1f}%, breach_risk={top.get('breach_risk_pct', 0):.1f}%)."
                )
            else:
                summary = (
                    f"Selected '{top.get('name', 'N/A')}' (width={top.get('width_m', 0)}m, "
                    f"saved={top.get('wui_saved_pct', 0):.1f}%, breach_risk={top.get('breach_risk_pct', 0):.1f}%). "
                    f"Rejected '{rej_name}' due to {rejected.get('breach_risk_pct', 0):.1f}% spotting breach risk."
                )
        else:
            summary = user_payload.get("causal_summary", "Tactical firebreak packet compressed.")

        return {
            "summary": summary,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "est_jetson_ms": est_jetson_ms,
        }


@dataclass
class OllamaEdgeLLMBackend:
    """Optional live local Edge LLM via Ollama HTTP API (e.g., qwen2.5:1.5b), with graceful fallback."""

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
            "options": {"temperature": 0.1, "num_predict": 90},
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
                eval_count = int(data.get("eval_count", 80))
                eval_dur_ms = float(data.get("eval_duration", 1_500_000_000)) / 1e6
                return {
                    "summary": text or self._fallback.reason(system_prompt, user_payload)["summary"],
                    "prompt_tokens": int(data.get("prompt_eval_count", 160)),
                    "completion_tokens": eval_count,
                    "est_jetson_ms": eval_dur_ms,
                }
        except (urllib.error.URLError, TimeoutError, ValueError):
            fb = self._fallback.reason(system_prompt, user_payload)
            fb["fallback_used"] = True
            return fb


class PerceptionAssimilatorAgent:
    """Agent 1: Diagnoses System 1 predictive-coding surprise & smoke-occluded state."""

    def __init__(self, llm: EdgeLLMBackend) -> None:
        self.llm = llm

    def assess(self, step: int, diag: Dict[str, float], trigger_reason: str) -> Dict[str, Any]:
        payload = {
            "agent_role": "perception",
            "step": step,
            "trigger_reason": trigger_reason,
            **diag,
        }
        res = self.llm.reason(
            "You are an on-board satellite wildfire perception agent. Summarize physical state shift.",
            payload,
        )
        return {
            "step": step,
            "trigger_reason": trigger_reason,
            "surprise_score": diag["surprise_score"],
            "est_wind_mph": diag["est_wind_mph"],
            "smoke_occlusion_pct": diag["smoke_occlusion_pct"],
            "assessment_text": res["summary"],
            "est_jetson_ms": res["est_jetson_ms"],
        }


class WorldModelPlannerAgent:
    """Agent 2: Proposes geographic firebreak candidates & queries System 1 counterfactual rollouts."""

    def __init__(self, llm: EdgeLLMBackend) -> None:
        self.llm = llm

    def propose_candidates(self, current_step: int, est_wind_mph: float) -> List[FirebreakAction]:
        """Generate geographically grounded Southern California firebreak options."""
        # 1) Close-in narrow dozer line (fast lead time, but vulnerable to Santa Ana spotting).
        close_narrow = FirebreakAction(
            name="CloseIn_Narrow_50m",
            points=[(18, 36), (34, 48)],
            width_cells=1,
            issued_step=current_step,
            lead_time_steps=1,
            rationale="Fast narrow line close to NE ignition.",
        )
        # 2) Mid-canyon wide ridge setback (100m width, 2-step lead time, cuts spotting breach).
        ridge_wide = FirebreakAction(
            name="CanyonRidge_Wide_100m",
            points=[(22, 16), (40, 38)],
            width_cells=2,
            issued_step=current_step,
            lead_time_steps=2,
            rationale="Wide ridge setback perpendicular to Santa Ana corridor.",
        )
        # 3) Highway-reinforced containment line (100m width along SW road corridor).
        highway_line = FirebreakAction(
            name="CoastalHwy_Reinforced_100m",
            points=[(28, 4), (48, 32)],
            width_cells=2,
            issued_step=current_step,
            lead_time_steps=2,
            rationale="Reinforces existing coastal highway ahead of WUI.",
        )
        # 4) Ultra-wide WUI direct perimeter shield (150m width, 2-step lead time, protects Palisades core).
        wui_shield = FirebreakAction(
            name="WUI_Perimeter_Shield_150m",
            points=[(33, 2), (44, 24), (54, 28)],
            width_cells=3,
            issued_step=current_step,
            lead_time_steps=2,
            rationale="Heavy 150m retardant+dozer shield wrapping WUI boundary.",
        )
        return [close_narrow, ridge_wide, highway_line, wui_shield]

    def plan(
        self,
        world_model: EdgeLatentWorldModel,
        existing_actions: List[FirebreakAction],
        current_step: int,
        budget_km: float = 14.0,
        remaining_total_km: float = 18.0,
    ) -> Dict[str, Any]:
        existing_names = {a.name for a in existing_actions}
        candidates = [
            c
            for c in self.propose_candidates(current_step, world_model.est_wind_mph)
            if c.length_km <= min(budget_km, remaining_total_km) and c.name not in existing_names
        ]
        if not candidates:
            return {
                "chosen_eval": PlanEvaluation(None, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                "all_evals": [],
                "wm_plan_ms": 0.0,
                "llm_plan_ms": 0.0,
                "planner_rationale": "Cumulative firebreak budget exhausted; monitoring active containment.",
            }

        evals, wm_ms = world_model.plan_firebreak_cem(
            candidates, existing_actions, current_step=current_step, horizon=8
        )
        best = evals[0]
        other_evals = [e for e in evals[1:]]
        worst_or_risky = max(other_evals, key=lambda e: e.breach_risk_pct) if other_evals else None

        payload = {
            "agent_role": "planner",
            "top_candidate": {
                "name": best.action.name if best.action else "None",
                "width_m": best.action.width_m if best.action else 0,
                "wui_saved_pct": best.wui_saved_pct,
                "breach_risk_pct": best.breach_risk_pct,
            },
            "rejected_candidate": {
                "name": worst_or_risky.action.name if (worst_or_risky and worst_or_risky.action) else "None",
                "breach_risk_pct": worst_or_risky.breach_risk_pct if worst_or_risky else 0.0,
            },
        }
        res = self.llm.reason(
            "You are an on-board wildfire intervention planner. Explain choice concisely.",
            payload,
        )
        return {
            "chosen_eval": best,
            "all_evals": evals,
            "wm_plan_ms": wm_ms,
            "llm_plan_ms": res["est_jetson_ms"],
            "planner_rationale": res["summary"],
        }


class DownlinkCommanderAgent:
    """Agent 3: Compresses multi-agent decision into <2 KB structured tactical downlink packet."""

    def __init__(self, llm: EdgeLLMBackend) -> None:
        self.llm = llm

    def build_packet(
        self,
        step: int,
        assessment: Dict[str, Any],
        plan_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        best: PlanEvaluation = plan_result["chosen_eval"]
        act = best.action
        packet = {
            "packet_type": "SATFIRE_TACTICAL_ALERT_V1",
            "step": step,
            "time_min": step * 15,
            "trigger_reason": assessment["trigger_reason"],
            "cognitive_surprise_St": round(assessment["surprise_score"], 3),
            "est_wind_mph": round(assessment["est_wind_mph"], 1),
            "smoke_occlusion_pct": round(assessment["smoke_occlusion_pct"], 1),
            "recommended_firebreak": {
                "name": act.name if act else "NONE",
                "polyline_cells": act.points if act else [],
                "width_m": act.width_m if act else 0,
                "length_km": round(act.length_km, 2) if act else 0.0,
                "lead_time_min": (act.lead_time_steps * 15) if act else 0,
            },
            "counterfactual_metrics": {
                "expected_wui_saved_pct": round(best.wui_saved_pct, 2),
                "cvar85_wui_loss_pct": round(best.cvar85_wui_loss_pct, 2),
                "spotting_breach_risk_pct": round(best.breach_risk_pct, 1),
            },
            "causal_rationale": plan_result["planner_rationale"],
        }
        serialized = json.dumps(packet, ensure_ascii=True)
        packet["payload_bytes"] = len(serialized.encode("utf-8"))
        return packet


class OnBoardDualBrainSatellite:
    """Coordinates System 1 (always-on World Model) and System 2 (event-driven Edge LLM)."""

    def __init__(
        self,
        world_model: EdgeLatentWorldModel,
        llm_backend: Optional[EdgeLLMBackend] = None,
        surprise_threshold: float = 1.35,
        max_total_length_km: float = 18.0,
        max_actions: int = 2,
    ) -> None:
        self.wm = world_model
        self.llm = llm_backend or LocalEdgeSLMBackend()
        self.surprise_threshold = surprise_threshold
        self.max_total_length_km = max_total_length_km
        self.max_actions = max_actions

        self.perception_agent = PerceptionAssimilatorAgent(self.llm)
        self.planner_agent = WorldModelPlannerAgent(self.llm)
        self.downlink_agent = DownlinkCommanderAgent(self.llm)

        self.committed_actions: List[FirebreakAction] = []
        self.packets: List[Dict[str, Any]] = []
        self.wake_steps: List[int] = []

    def process_satellite_frame(
        self, obs: SatelliteObservation
    ) -> Dict[str, Any]:
        """Execute one 15-min on-board cognitive cycle."""
        if obs.step > 0:
            self.wm.predict_prior_step(self.committed_actions, obs.step)

        diag = self.wm.assimilate_and_compute_surprise(obs)
        trigger_reason: Optional[str] = None
        if obs.step == 0:
            trigger_reason = "INITIAL_IGNITION_DETECTED"
        elif diag["surprise_score"] > self.surprise_threshold:
            trigger_reason = "PREDICTIVE_CODING_SURPRISE_SPIKE"

        woke_system2 = trigger_reason is not None
        downlink_bytes = 0
        packet: Optional[Dict[str, Any]] = None
        wm_plan_ms = 0.0
        llm_total_ms = 0.0

        if woke_system2 and trigger_reason is not None:
            self.wake_steps.append(obs.step)
            used_km = sum(a.length_km for a in self.committed_actions)
            rem_km = max(0.0, self.max_total_length_km - used_km)
            if len(self.committed_actions) < self.max_actions and rem_km > 0.5:
                assessment = self.perception_agent.assess(obs.step, diag, trigger_reason)
                plan_res = self.planner_agent.plan(
                    self.wm, self.committed_actions, current_step=obs.step, remaining_total_km=rem_km
                )
                chosen: Optional[FirebreakAction] = plan_res["chosen_eval"].action
                if chosen is not None and all(a.name != chosen.name for a in self.committed_actions):
                    self.committed_actions.append(chosen)

                packet = self.downlink_agent.build_packet(obs.step, assessment, plan_res)
                self.packets.append(packet)
                downlink_bytes = int(packet["payload_bytes"])
                wm_plan_ms = float(plan_res["wm_plan_ms"])
                llm_total_ms = float(assessment["est_jetson_ms"] + plan_res["llm_plan_ms"])
            else:
                woke_system2 = False
                trigger_reason = None

        return {
            "step": obs.step,
            "surprise_score": diag["surprise_score"],
            "est_wind_mph": diag["est_wind_mph"],
            "smoke_occlusion_pct": diag["smoke_occlusion_pct"],
            "woke_system2": woke_system2,
            "trigger_reason": trigger_reason,
            "raw_frame_bytes": obs.raw_frame_bytes,
            "downlink_bytes": downlink_bytes,
            "wm_plan_ms": wm_plan_ms,
            "llm_total_ms": llm_total_ms,
            "packet": packet,
        }
