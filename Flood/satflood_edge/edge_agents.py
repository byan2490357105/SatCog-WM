"""System 2: Event-driven 1.5B-3B INT4 Edge LLM Multi-Agent for Flash-Flood Control & ETA."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol

from .satellite_sensor import FloodSatelliteObservation
from .valencia_sim import FloodGateAction
from .world_model import EdgeHydroWorldModel, HydroPlanEvaluation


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
            rain = user_payload.get("est_upland_rain_mmh", 0.0)
            cloud = user_payload.get("cloud_cover_pct", 90.0)
            gauge_ok = user_payload.get("gauge_alive", 1.0) > 0.5
            g_str = "online" if gauge_ok else "DESTROYED (SAR takeover active)"
            summary = (
                f"Surprise S_t={user_payload.get('surprise_score', 0):.2f} under {cloud:.1f}% cloud cover: "
                f"upland GPM={rain:.0f} mm/h burst detected; ground gauge {g_str}; rain-free Paiporta corridor at risk."
            )
        elif role == "planner":
            top = user_payload.get("top_candidate", {})
            rej = user_payload.get("rejected_candidate", {})
            eta = top.get("predicted_eta_min")
            eta_str = f"{eta} min" if eta is not None else "contained"
            summary = (
                f"Selected '{top.get('name')}' (peak={top.get('predicted_peak_m3s', 0):.0f} m3/s, "
                f"urban_saved={top.get('urban_saved_pct', 0):.1f}%, ETA={eta_str}). "
                f"Rejected '{rej.get('name')}' due to peak-stacking surge ({rej.get('predicted_peak_m3s', 0):.0f} m3/s)."
            )
        else:
            summary = user_payload.get("causal_summary", "Hydrological tactical alert compressed.")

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


class HydroPerceptionAgent:
    """Agent 1: Diagnoses cloud-blind SAR channel swell, GPM burst & gauge outage."""

    def __init__(self, llm: EdgeLLMBackend) -> None:
        self.llm = llm

    def assess(self, step: int, diag: Dict[str, float], trigger_reason: str) -> Dict[str, Any]:
        payload = {"agent_role": "perception", "step": step, "trigger_reason": trigger_reason, **diag}
        res = self.llm.reason(
            "You are an on-board satellite hydrology perception agent. Summarize flash-flood state shift.",
            payload,
        )
        return {
            "step": step,
            "trigger_reason": trigger_reason,
            **diag,
            "assessment_text": res["summary"],
            "est_jetson_ms": res["est_jetson_ms"],
        }


class HydroWorldModelPlannerAgent:
    """Agent 2: Proposes topological gate/diversion policies & queries System 1 counterfactuals."""

    def __init__(self, llm: EdgeLLMBackend) -> None:
        self.llm = llm

    def propose_candidates(self, current_step: int) -> List[FloodGateAction]:
        return [
            FloodGateAction(
                name="Naive_Reservoir_Dump",
                reservoir_release_ratio=0.95,
                diversion_north=0.0,
                diversion_south=0.0,
                issued_step=current_step,
                lead_time_steps=1,
                rationale="Panic reservoir release without diversion (high peak-stacking risk).",
            ),
            FloodGateAction(
                name="Reservoir_Hold_Only",
                reservoir_release_ratio=0.25,
                diversion_north=0.0,
                diversion_south=0.0,
                issued_step=current_step,
                lead_time_steps=1,
                rationale="Hold upstream reservoir; no midstream tributary diversion.",
            ),
            FloodGateAction(
                name="Single_North_Diversion",
                reservoir_release_ratio=0.35,
                diversion_north=0.40,
                diversion_south=0.0,
                issued_step=current_step,
                lead_time_steps=1,
                rationale="Stagger reservoir + divert to North retention basin only.",
            ),
            FloodGateAction(
                name="Optimal_PeakStagger_DualDiversion",
                reservoir_release_ratio=0.24,
                diversion_north=0.42,
                diversion_south=0.42,
                issued_step=current_step,
                lead_time_steps=1,
                rationale="Hold reservoir to stagger peak + engage dual North/South retention basins.",
            ),
        ]

    def plan(self, wm: EdgeHydroWorldModel, current_step: int) -> Dict[str, Any]:
        candidates = self.propose_candidates(current_step)
        evals, wm_ms = wm.plan_hydro_interventions(candidates, current_step=current_step, horizon=8)
        best = evals[0]
        worst = max(evals, key=lambda e: e.predicted_peak_m3s)

        payload = {
            "agent_role": "planner",
            "top_candidate": {
                "name": best.action.name if best.action else "None",
                "predicted_peak_m3s": best.predicted_peak_m3s,
                "urban_saved_pct": best.urban_saved_pct,
                "predicted_eta_min": best.predicted_eta_min,
            },
            "rejected_candidate": {
                "name": worst.action.name if worst.action else "None",
                "predicted_peak_m3s": worst.predicted_peak_m3s,
            },
        }
        res = self.llm.reason(
            "You are an on-board floodgate planner. Explain optimal policy and why peak-stacking was rejected.",
            payload,
        )
        return {
            "chosen_eval": best,
            "all_evals": evals,
            "wm_plan_ms": wm_ms,
            "llm_plan_ms": res["est_jetson_ms"],
            "planner_rationale": res["summary"],
        }


class DownlinkAlertCommanderAgent:
    """Agent 3: Compresses gate dispatch & rain-free urban ETA cutoff into <2 KB JSON packet."""

    def __init__(self, llm: EdgeLLMBackend) -> None:
        self.llm = llm

    def build_packet(
        self,
        step: int,
        assessment: Dict[str, Any],
        plan_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        best: HydroPlanEvaluation = plan_result["chosen_eval"]
        act = best.action
        eta = best.predicted_eta_min
        cutoff_action = (
            f"CLOSE_UNDERPASSES_AND_METRO_IN_{max(15, eta - 15)}_MIN"
            if eta is not None
            else "PRECAUTIONARY_STANDBY_CHANNEL_CONTAINED"
        )
        packet = {
            "packet_type": "SATFLOOD_TACTICAL_ALERT_V1",
            "step": step,
            "time_min": step * 30,
            "trigger_reason": assessment["trigger_reason"],
            "cognitive_surprise_St": round(assessment["surprise_score"], 3),
            "cloud_cover_pct": round(assessment["cloud_cover_pct"], 1),
            "ground_gauge_status": "ONLINE" if assessment["gauge_alive"] > 0.5 else "DESTROYED_SAR_ONLY",
            "recommended_gate_dispatch": {
                "policy_name": act.name if act else "NONE",
                "reservoir_release_ratio": act.reservoir_release_ratio if act else 0.65,
                "diversion_north_ratio": act.diversion_north if act else 0.0,
                "diversion_south_ratio": act.diversion_south if act else 0.0,
                "lead_time_min": (act.lead_time_steps * 30) if act else 0,
            },
            "rain_free_urban_eta_alert": {
                "target_districts": ["Torrent", "Paiporta", "Catarroja"],
                "overtopping_eta_min": eta,
                "civil_defense_action": cutoff_action,
            },
            "counterfactual_metrics": {
                "predicted_peak_m3s": round(best.predicted_peak_m3s, 1),
                "urban_saved_pct": round(best.urban_saved_pct, 2),
                "cvar85_urban_loss_pct": round(best.cvar85_urban_loss_pct, 2),
            },
            "causal_rationale": plan_result["planner_rationale"],
        }
        serialized = json.dumps(packet, ensure_ascii=True)
        packet["payload_bytes"] = len(serialized.encode("utf-8"))
        return packet


class OnBoardDualBrainFloodSatellite:
    """Coordinates System 1 (always-on Hydro World Model) and System 2 (event-driven Edge LLM)."""

    def __init__(
        self,
        world_model: EdgeHydroWorldModel,
        llm_backend: Optional[EdgeLLMBackend] = None,
        surprise_threshold: float = 1.35,
    ) -> None:
        self.wm = world_model
        self.llm = llm_backend or LocalEdgeSLMBackend()
        self.surprise_threshold = surprise_threshold

        self.perception_agent = HydroPerceptionAgent(self.llm)
        self.planner_agent = HydroWorldModelPlannerAgent(self.llm)
        self.downlink_agent = DownlinkAlertCommanderAgent(self.llm)

        self.active_policy = FloodGateAction("Default_Open", 0.65, 0.0, 0.0, 0, 0)
        self.packets: List[Dict[str, Any]] = []
        self.wake_steps: List[int] = []

    def process_satellite_frame(self, obs: FloodSatelliteObservation) -> Dict[str, Any]:
        if obs.step > 0:
            self.wm.predict_prior_step(self.active_policy)

        diag = self.wm.assimilate_and_compute_surprise(obs)
        trigger_reason: Optional[str] = None
        if obs.step == 0:
            trigger_reason = "INITIAL_STORM_ONSET"
        elif diag["surprise_score"] > self.surprise_threshold:
            trigger_reason = (
                "GAUGE_LOSS_AND_SURGE_SURPRISE" if diag["gauge_alive"] < 0.5 else "DANA_CONVECTIVE_SURGE_SPIKE"
            )

        woke_system2 = trigger_reason is not None
        downlink_bytes = 0
        packet: Optional[Dict[str, Any]] = None
        wm_plan_ms = 0.0
        llm_total_ms = 0.0

        if woke_system2 and trigger_reason is not None:
            self.wake_steps.append(obs.step)
            assessment = self.perception_agent.assess(obs.step, diag, trigger_reason)
            plan_res = self.planner_agent.plan(self.wm, current_step=obs.step)
            chosen: Optional[FloodGateAction] = plan_res["chosen_eval"].action
            if chosen is not None:
                self.active_policy = chosen
            packet = self.downlink_agent.build_packet(obs.step, assessment, plan_res)
            self.packets.append(packet)
            downlink_bytes = int(packet["payload_bytes"])
            wm_plan_ms = float(plan_res["wm_plan_ms"])
            llm_total_ms = float(assessment["est_jetson_ms"] + plan_res["llm_plan_ms"])

        return {
            "step": obs.step,
            "surprise_score": diag["surprise_score"],
            "est_upland_rain_mmh": diag["est_upland_rain_mmh"],
            "cloud_cover_pct": diag["cloud_cover_pct"],
            "est_q_m3s": diag["est_q_m3s"],
            "gauge_alive": diag["gauge_alive"],
            "woke_system2": woke_system2,
            "trigger_reason": trigger_reason,
            "raw_frame_bytes": obs.raw_frame_bytes,
            "downlink_bytes": downlink_bytes,
            "wm_plan_ms": wm_plan_ms,
            "llm_total_ms": llm_total_ms,
            "packet": packet,
        }
