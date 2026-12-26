"""System 2: Event-driven 1.5B-3B INT4 Edge LLM Multi-Agent for Sectorized Typhoon Defense."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol

from .satellite_sensor import TyphoonSatelliteObservation
from .world_model import CoastalPlanEvaluation, EdgeTyphoonWorldModel
from .yagi_sim import CoastalDefenseAction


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
        completion_tokens = 115
        est_jetson_ms = (completion_tokens / self.tokens_per_sec) * 1000.0
        role = user_payload.get("agent_role", "planner")
        if role == "perception":
            vmax = user_payload.get("est_vmax_kt", 88.0)
            scat = user_payload.get("scat_vmax_kt", 75.0)
            tb = user_payload.get("tb_k", 205.0)
            vr = user_payload.get("est_vel_r", 0.0)
            summary = (
                f"Surprise S_t={user_payload.get('surprise_score', 0):.2f}: Himawari IR Tb={tb:.1f}K + SAR confirm "
                f"RI to {vmax:.0f}kt (scatterometer saturated at {scat:.0f}kt); track drift vel_r={vr:.2f} shifts dangerous semicircle N."
            )
        elif role == "planner":
            top = user_payload.get("top_plan", {})
            rej = user_payload.get("rejected_plan", {})
            summary = (
                f"Selected '{top.get('name')}' (levels={top.get('levels')}, net_prot={top.get('net_prot_pct', 0):.1f}%). "
                f"Rejected '{rej.get('name')}' due to {rej.get('infra_dmg_pct', 0):.1f}% infra damage + {rej.get('lock_loss_pct', 0):.1f}% econ cost."
            )
        else:
            summary = user_payload.get("causal_summary", "Sectorized typhoon surge & grid alert compressed.")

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


class VortexPerceptionAgent:
    """Agent 1: Diagnoses Himawari IR RI cooling, scatterometer saturation & track wobble."""

    def __init__(self, llm: EdgeLLMBackend) -> None:
        self.llm = llm

    def assess(self, step: int, diag: Dict[str, float], trigger_reason: str) -> Dict[str, Any]:
        payload = {"agent_role": "perception", "step": step, "trigger_reason": trigger_reason, **diag}
        res = self.llm.reason(
            "You are an on-board typhoon perception agent. Summarize RI and dangerous semicircle shift.",
            payload,
        )
        return {
            "step": step,
            "trigger_reason": trigger_reason,
            **diag,
            "assessment_text": res["summary"],
            "est_jetson_ms": res["est_jetson_ms"],
        }


class CoastalDefensePlannerAgent:
    """Agent 2: Evaluates sectorized storm-gate & grid islanding vs. economic shutdown trade-offs."""

    def __init__(self, llm: EdgeLLMBackend) -> None:
        self.llm = llm

    def propose_candidates(self, current_step: int) -> List[CoastalDefenseAction]:
        return [
            CoastalDefenseAction(
                name="Standby_Keep_All_Open",
                sector_levels=(0, 0, 0),
                issued_step=current_step,
                lead_time_steps=2,
                rationale="Keep all ports & grids open until threat confirmed.",
            ),
            CoastalDefenseAction(
                name="Lock_South_StaleNWP",
                sector_levels=(0, 0, 2),
                issued_step=current_step,
                lead_time_steps=2,
                rationale="Lock only Sector_S per stale NWP track.",
            ),
            CoastalDefenseAction(
                name="Lock_All_Blindly",
                sector_levels=(2, 2, 2),
                issued_step=current_step,
                lead_time_steps=2,
                rationale="Full coastal port & grid shutdown across N, C, S.",
            ),
            CoastalDefenseAction(
                name="Lock_Center_And_North_Partial",
                sector_levels=(1, 2, 0),
                issued_step=current_step,
                lead_time_steps=2,
                rationale="Full lockdown Sector_C, partial Sector_N, keep Sector_S open.",
            ),
            CoastalDefenseAction(
                name="Optimal_Lock_North_Center_Open_South",
                sector_levels=(2, 2, 0),
                issued_step=current_step,
                lead_time_steps=2,
                rationale="Close storm gates & island grids in dangerous semicircle (N & C); keep S open.",
            ),
        ]

    def plan(self, wm: EdgeTyphoonWorldModel, current_levels: List[int], current_step: int) -> Dict[str, Any]:
        candidates = self.propose_candidates(current_step)
        evals, wm_ms = wm.plan_coastal_defense(candidates, current_levels, current_step=current_step, horizon=8)
        best = evals[0]
        worst = max(evals, key=lambda e: e.expected_infra_damage_pct + e.expected_lockdown_loss_pct)

        payload = {
            "agent_role": "planner",
            "top_plan": {
                "name": best.action.name,
                "levels": best.action.sector_levels,
                "net_prot_pct": best.expected_net_protection_pct,
            },
            "rejected_plan": {
                "name": worst.action.name,
                "infra_dmg_pct": worst.expected_infra_damage_pct,
                "lock_loss_pct": worst.expected_lockdown_loss_pct,
            },
        }
        res = self.llm.reason(
            "You are an on-board coastal surge/grid planner. Explain sectorized defense choice.",
            payload,
        )
        return {
            "chosen_eval": best,
            "all_evals": evals,
            "wm_plan_ms": wm_ms,
            "llm_plan_ms": res["est_jetson_ms"],
            "planner_rationale": res["summary"],
        }


class DownlinkMarineGridCommanderAgent:
    """Agent 3: Compresses sectorized gate & HV grid islanding dispatch into <2 KB JSON packet."""

    def __init__(self, llm: EdgeLLMBackend) -> None:
        self.llm = llm

    def build_packet(
        self,
        step: int,
        assessment: Dict[str, Any],
        plan_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        best: CoastalPlanEvaluation = plan_result["chosen_eval"]
        act = best.action
        lvl_map = {0: "OPEN", 1: "PARTIAL_REINFORCE", 2: "FULL_GATE_CLOSE_AND_GRID_ISLAND"}
        packet = {
            "packet_type": "SATTYPHOON_TACTICAL_ALERT_V1",
            "step": step,
            "time_hr": step * 2,
            "trigger_reason": assessment["trigger_reason"],
            "cognitive_surprise_St": round(assessment["surprise_score"], 3),
            "latent_vortex_state": {
                "est_vmax_kt": round(assessment["est_vmax_kt"], 1),
                "scatterometer_saturated_kt": round(assessment["scat_vmax_kt"], 1),
                "est_p_min_hpa": round(assessment["est_p_min_hpa"], 1),
                "himawari_eyewall_tb_k": round(assessment["tb_k"], 1),
            },
            "sectorized_dispatch": {
                "policy_name": act.name,
                "Sector_N_QuangNinh": lvl_map[act.sector_levels[0]],
                "Sector_C_HaiPhong": lvl_map[act.sector_levels[1]],
                "Sector_S_RedRiver": lvl_map[act.sector_levels[2]],
                "lead_time_hr": act.lead_time_steps * 2,
            },
            "counterfactual_metrics": {
                "predicted_surges_m_NCS": [round(x, 2) for x in best.predicted_surges_m],
                "expected_net_protection_pct": round(best.expected_net_protection_pct, 1),
                "expected_infra_damage_pct": round(best.expected_infra_damage_pct, 1),
                "expected_lockdown_loss_pct": round(best.expected_lockdown_loss_pct, 1),
            },
            "causal_rationale": plan_result["planner_rationale"],
        }
        serialized = json.dumps(packet, ensure_ascii=True)
        packet["payload_bytes"] = len(serialized.encode("utf-8"))
        return packet


class OnBoardDualBrainTyphoonSatellite:
    """Coordinates System 1 (always-on Vortex World Model) and System 2 (event-driven Edge LLM)."""

    def __init__(
        self,
        world_model: EdgeTyphoonWorldModel,
        llm_backend: Optional[EdgeLLMBackend] = None,
        surprise_threshold: float = 1.95,
    ) -> None:
        self.wm = world_model
        self.llm = llm_backend or LocalEdgeSLMBackend()
        self.surprise_threshold = surprise_threshold

        self.perception_agent = VortexPerceptionAgent(self.llm)
        self.planner_agent = CoastalDefensePlannerAgent(self.llm)
        self.downlink_agent = DownlinkMarineGridCommanderAgent(self.llm)

        self.current_policy = CoastalDefenseAction("Standby_Keep_All_Open", (0, 0, 0), 0, 0)
        self.packets: List[Dict[str, Any]] = []
        self.wake_steps: List[int] = []

    def process_satellite_frame(
        self, obs: TyphoonSatelliteObservation, active_levels: List[int]
    ) -> Dict[str, Any]:
        if obs.step > 0:
            self.wm.predict_prior_step()

        diag = self.wm.assimilate_and_compute_surprise(obs)
        trigger_reason: Optional[str] = None
        if obs.step == 0:
            trigger_reason = "INITIAL_TYPHOON_APPROACH"
        elif diag["surprise_score"] > self.surprise_threshold:
            trigger_reason = "NEARSHORE_RI_AND_WOBBLE_SURPRISE"

        woke_system2 = trigger_reason is not None
        downlink_bytes = 0
        packet: Optional[Dict[str, Any]] = None
        wm_plan_ms = 0.0
        llm_total_ms = 0.0
        new_action: Optional[CoastalDefenseAction] = None

        if woke_system2 and trigger_reason is not None:
            self.wake_steps.append(obs.step)
            assessment = self.perception_agent.assess(obs.step, diag, trigger_reason)
            plan_res = self.planner_agent.plan(self.wm, active_levels, current_step=obs.step)
            chosen = plan_res["chosen_eval"].action
            if chosen.sector_levels != self.current_policy.sector_levels or obs.step == 0:
                self.current_policy = chosen
                new_action = chosen

            packet = self.downlink_agent.build_packet(obs.step, assessment, plan_res)
            self.packets.append(packet)
            downlink_bytes = int(packet["payload_bytes"])
            wm_plan_ms = float(plan_res["wm_plan_ms"])
            llm_total_ms = float(assessment["est_jetson_ms"] + plan_res["llm_plan_ms"])

        return {
            "step": obs.step,
            "surprise_score": diag["surprise_score"],
            "est_vmax_kt": diag["est_vmax_kt"],
            "scat_vmax_kt": diag["scat_vmax_kt"],
            "est_p_min_hpa": diag["est_p_min_hpa"],
            "tb_k": diag["tb_k"],
            "woke_system2": woke_system2,
            "trigger_reason": trigger_reason,
            "new_action": new_action,
            "raw_frame_bytes": obs.raw_frame_bytes,
            "downlink_bytes": downlink_bytes,
            "wm_plan_ms": wm_plan_ms,
            "llm_total_ms": llm_total_ms,
            "packet": packet,
        }
