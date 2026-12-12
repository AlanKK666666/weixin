"""Critical-state scoring and local discrete-intent selection."""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Tuple

import numpy as np

from .differential import hji_value, relative_range_closure
from .types import (
    AgentSnapshot,
    DecisionLayerConfig,
    DiscreteIntent,
    TargetSnapshot,
    normalize_discrete_intent,
)


def critical_state_scores(
    agent: AgentSnapshot,
    target: TargetSnapshot,
    *,
    config: Optional[DecisionLayerConfig] = None,
    hji: Optional[float] = None,
) -> Dict[DiscreteIntent, float]:
    """
    Continuous critical-state scores for intercept / pursuit / encirclement.

    Features: distance, LOS closure, reduced HJI value, residual fuel, target threat.
    Higher score ⇒ more preferred local intent.
    """
    cfg = config or DecisionLayerConfig()
    dist, closure = relative_range_closure(agent.state, target.state)
    r_int = float(max(cfg.intercept_dist_m, 1.0))
    r_enc = float(max(cfg.encircle_dist_m, r_int + 1.0))
    v_ref = float(max(cfg.speed_ref_mps, 1e-3))

    if hji is None:
        hji = float(hji_value(agent.state, target.state, config=cfg))
    else:
        hji = float(hji)
    hji_norm = float(np.clip(hji / max(float(cfg.hji_cost_scale), 1e-9), 0.0, 3.0))
    dist_norm = float(np.clip(dist / r_enc, 0.0, 2.0))
    closure_norm = float(np.clip(closure / v_ref, -1.5, 1.5))
    fuel_norm = float(np.clip(agent.fuel, 0.0, 2.0))
    threat_norm = float(np.clip(target.threat, 0.0, 2.0))

    w_h = float(cfg.critical_hji_weight)
    w_d = float(cfg.critical_dist_weight)
    w_c = float(cfg.critical_closure_weight)
    w_f = float(cfg.critical_fuel_weight)
    w_t = float(cfg.critical_threat_weight)

    # Regime gates (distance-driven) so a closing trajectory switches intent:
    # far → pursuit, mid-ring → encirclement, close+closing → intercept.
    # HJI / fuel / threat act as continuous modifiers, not sole drivers.
    close_gate = float(np.clip(1.0 - dist / r_int, 0.0, 1.0))
    mid_center = 0.55 * r_enc
    mid_width = max(0.45 * r_enc, 1.0)
    mid_gate = float(np.clip(1.0 - abs(dist - mid_center) / mid_width, 0.0, 1.0))
    far_gate = float(np.clip(dist_norm - 0.35, 0.0, 1.5))

    score_intercept = (
        1.15 * close_gate
        + w_c * max(0.0, closure_norm) * close_gate
        + w_d * close_gate
        - 0.15 * w_h * hji_norm
        + w_f * (fuel_norm - 0.3) * 0.2
        + w_t * threat_norm * 0.15
    )
    score_encirclement = (
        1.05 * mid_gate
        + 0.10 * hji_norm * mid_gate
        - 0.08 * max(0.0, closure_norm - 0.5)
        + w_f * 0.05 * fuel_norm
        + w_t * 0.15 * threat_norm
        + 0.15 * w_d * mid_gate
    )
    score_pursuit = (
        0.95 * far_gate
        + 0.20 * w_h * hji_norm * far_gate
        - w_c * min(0.0, closure_norm)
        - w_f * 0.05 * max(0.0, 1.0 - fuel_norm)
        + w_t * 0.08 * threat_norm
        + 0.25 * w_d * far_gate
    )
    return {
        "intercept": float(score_intercept),
        "pursuit": float(score_pursuit),
        "encirclement": float(score_encirclement),
    }


def select_local_intent(
    agent: AgentSnapshot,
    target: TargetSnapshot,
    *,
    config: Optional[DecisionLayerConfig] = None,
    hji: Optional[float] = None,
    forced: Optional[str] = None,
    previous_intent: Optional[str] = None,
) -> Tuple[DiscreteIntent, float, Dict[str, float]]:
    """
    Pick the highest-scoring local discrete intent with optional hysteresis.

    Returns ``(intent, winning_score, all_scores)``.
    Accepts optional ``forced`` intent (including blue alias ``encircle``).
    """
    cfg = config or DecisionLayerConfig()
    if forced is not None:
        intent = normalize_discrete_intent(forced)
        scores = critical_state_scores(agent, target, config=cfg, hji=hji)
        return intent, float(scores[intent]), {k: float(v) for k, v in scores.items()}

    scores = critical_state_scores(agent, target, config=cfg, hji=hji)
    intent = max(scores.items(), key=lambda kv: (kv[1], kv[0]))[0]
    if previous_intent is not None:
        prev = normalize_discrete_intent(previous_intent)
        hyst = float(getattr(cfg, "intent_hysteresis", 0.08))
        if prev in scores and float(scores[intent]) < float(scores[prev]) + hyst:
            intent = prev
    return intent, float(scores[intent]), {k: float(v) for k, v in scores.items()}


def select_intents_for_assignments(
    agents: Mapping[str, AgentSnapshot],
    targets: Mapping[str, TargetSnapshot],
    assignments: Mapping[str, str],
    *,
    config: Optional[DecisionLayerConfig] = None,
) -> Dict[str, Tuple[DiscreteIntent, float, Dict[str, float]]]:
    """Batch local selection keyed by agent_id."""
    out: Dict[str, Tuple[DiscreteIntent, float, Dict[str, float]]] = {}
    for aid, agent in agents.items():
        if not agent.alive:
            continue
        tid = assignments.get(aid)
        if tid is None or tid not in targets or not targets[tid].alive:
            # No valid target → default pursuit with zero score board.
            out[aid] = ("pursuit", 0.0, {"intercept": -1.0, "pursuit": 0.0, "encirclement": -1.0})
            continue
        out[aid] = select_local_intent(agent, targets[tid], config=config)
    return out
