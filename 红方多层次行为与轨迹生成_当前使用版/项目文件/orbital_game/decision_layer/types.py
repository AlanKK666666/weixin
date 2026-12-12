"""Faction-agnostic decision-layer types (contract intent I/O)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Literal, Mapping, Optional, Tuple

import numpy as np


DiscreteIntent = Literal["intercept", "pursuit", "encirclement"]
ConsensusState = Literal["local", "converged", "timeout", "disabled"]

DISCRETE_INTENTS: Tuple[DiscreteIntent, ...] = ("intercept", "pursuit", "encirclement")
CONSENSUS_STATES: Tuple[ConsensusState, ...] = ("local", "converged", "timeout", "disabled")

# Blue historical contract uses "encircle"; red / formal contract uses "encirclement".
_INTENT_ALIASES = {
    "encircle": "encirclement",
    "encirclement": "encirclement",
    "intercept": "intercept",
    "pursuit": "pursuit",
}


def normalize_discrete_intent(name: str) -> DiscreteIntent:
    """Map accepted aliases to the formal discrete intent vocabulary."""
    key = str(name).strip().lower()
    mapped = _INTENT_ALIASES.get(key)
    if mapped is None:
        raise ValueError(
            f"unknown discrete intent {name!r}; expected intercept|pursuit|encirclement "
            f"(alias encircle allowed)"
        )
    return mapped  # type: ignore[return-value]


def to_blue_intent_name(name: str) -> str:
    """Map formal naming back to blue_intent.BlueIntent values."""
    intent = normalize_discrete_intent(name)
    return "encircle" if intent == "encirclement" else intent


@dataclass(frozen=True)
class IntentDecision:
    """Formal per-agent intent decision consumed by the action layer."""

    agent_id: str
    target_id: str
    discrete_intent: str  # "intercept"|"pursuit"|"encirclement"
    continuous_parameters: dict
    payoff_terms: dict
    critical_state_score: float
    confidence: float
    consensus_state: str  # "local"|"converged"|"timeout"|"disabled"
    valid_from_step: int


@dataclass(frozen=True)
class AgentSnapshot:
    """Plain kinematic + resource view of a controlled craft."""

    agent_id: str
    position: np.ndarray
    velocity: np.ndarray
    fuel: float = 1.0
    alive: bool = True

    @property
    def state(self) -> np.ndarray:
        return np.concatenate(
            [
                np.asarray(self.position, dtype=np.float64).reshape(3),
                np.asarray(self.velocity, dtype=np.float64).reshape(3),
            ]
        )


@dataclass(frozen=True)
class TargetSnapshot:
    """Plain kinematic view of an assigned / contested target."""

    target_id: str
    position: np.ndarray
    velocity: np.ndarray
    alive: bool = True
    threat: float = 0.0
    acceleration: Optional[np.ndarray] = None

    @property
    def state(self) -> np.ndarray:
        return np.concatenate(
            [
                np.asarray(self.position, dtype=np.float64).reshape(3),
                np.asarray(self.velocity, dtype=np.float64).reshape(3),
            ]
        )


@dataclass
class DecisionLayerConfig:
    """Tunables for critical-state scoring, HJI, MIP, and consensus."""

    intercept_dist_m: float = 2500.0
    encircle_dist_m: float = 4500.0
    formation_radius_m: float = 800.0
    capture_radius_m: float = 400.0
    speed_ref_mps: float = 2.0
    hji_grid_n: int = 16
    hji_iters: int = 12
    hji_u_max_mps2: float = 0.5
    hji_evader_u_max_mps2: float = 0.45
    hji_dt: float = 30.0
    hji_cost_scale: float = 0.001
    # Opt-in bounded six-dimensional HJI/Isaacs grid.  The legacy reduced
    # range/range-rate table remains the inexpensive default for business
    # runs; contract evidence enables this grid explicitly.
    full_hji_grid_enabled: bool = False
    full_hji_grid_n: int = 7
    full_hji_position_bound_m: float = 300.0
    full_hji_velocity_bound_mps: float = 3.0
    full_hji_horizon_s: float = 60.0
    full_hji_dt_s: float = 5.0
    full_hji_policy_max_iters: int = 40
    full_hji_policy_tol: float = 1.0e-5
    # B5 literal defender payoff J3 = integral exp(-rho*t)(||x||^2-||v||^2)dt.
    # Disabled in the red-only business configuration; algorithm-validation
    # cases enable it and optimize the defender's continuous control sequence.
    survival_payoff_enabled: bool = False
    survival_discount_rho: float = 0.01
    survival_horizon_steps: int = 8
    survival_dt_s: float = 5.0
    survival_optimizer_max_iters: int = 120
    survival_optimizer_ftol: float = 1.0e-10
    lyap_kp: float = 2e-5
    lyap_kd: float = 4e-4
    lyapunov_model: str = "contract_relative_twobody"
    mean_motion: float = 0.001108
    mu_earth: float = 3.986004418e14
    encircle_alpha: float = 0.35
    encircle_beta_time: float = 0.08
    critical_hji_weight: float = 0.45
    critical_dist_weight: float = 0.35
    critical_closure_weight: float = 0.20
    critical_fuel_weight: float = 0.10
    critical_threat_weight: float = 0.15
    consensus_enabled: bool = True
    consensus_max_rounds: int = 8
    consensus_timeout_rounds: int = 8
    consensus_stable_window: int = 2
    consensus_drop_prob: float = 0.0
    consensus_delay_rounds: int = 0
    seed: int = 0
    intent_hysteresis: float = 0.14


@dataclass
class ConsensusRecord:
    """Auditable distributed consensus trace (neighbor graph only)."""

    local_intents: Dict[str, str] = field(default_factory=dict)
    message_rounds: int = 0
    final_consensus: Dict[str, str] = field(default_factory=dict)
    failure_reason: Optional[str] = None
    mode: str = "enabled"
    consensus_states: Dict[str, str] = field(default_factory=dict)
    belief_history: list[Dict[str, str]] = field(default_factory=list)
    message_history: list[list[dict]] = field(default_factory=list)
    stable_streak_history: list[int] = field(default_factory=list)
    graph_components: list[list[str]] = field(default_factory=list)


def as_agent_map(agents: Mapping[str, AgentSnapshot] | Mapping[str, Mapping]) -> Dict[str, AgentSnapshot]:
    out: Dict[str, AgentSnapshot] = {}
    for aid, raw in agents.items():
        if isinstance(raw, AgentSnapshot):
            out[aid] = raw
            continue
        out[aid] = AgentSnapshot(
            agent_id=str(raw.get("agent_id", aid)),
            position=np.asarray(raw["position"], dtype=np.float64).reshape(3),
            velocity=np.asarray(raw.get("velocity", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3),
            fuel=float(raw.get("fuel", 1.0)),
            alive=bool(raw.get("alive", True)),
        )
    return out


def as_target_map(targets: Mapping[str, TargetSnapshot] | Mapping[str, Mapping]) -> Dict[str, TargetSnapshot]:
    out: Dict[str, TargetSnapshot] = {}
    for tid, raw in targets.items():
        if isinstance(raw, TargetSnapshot):
            out[tid] = raw
            continue
        out[tid] = TargetSnapshot(
            target_id=str(raw.get("target_id", tid)),
            position=np.asarray(raw["position"], dtype=np.float64).reshape(3),
            velocity=np.asarray(raw.get("velocity", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3),
            alive=bool(raw.get("alive", True)),
            threat=float(raw.get("threat", 0.0)),
            acceleration=(
                None
                if raw.get("acceleration") is None
                else np.asarray(raw["acceleration"], dtype=np.float64).reshape(3)
            ),
        )
    return out
