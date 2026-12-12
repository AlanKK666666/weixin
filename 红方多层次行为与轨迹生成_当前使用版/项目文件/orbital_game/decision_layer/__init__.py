"""Faction-agnostic decision layer (intent + differential + consensus).

Wraps and generalizes ``blue_intent`` / ``blue_intent_differential`` without
modifying those modules.  Discrete intents use the formal red-contract names
``intercept`` | ``pursuit`` | ``encirclement`` (alias ``encircle`` accepted).

The default HJI value is a reduced ``(r, v_r)`` table.  A bounded full-state
continuous-action solver is available only when explicitly enabled.
"""

from __future__ import annotations

from .consensus import consensus_from_config, run_distributed_consensus
from .differential import (
    encirclement_objective,
    escape_gap_and_coverage,
    hji_optimal_controls,
    full_state_hji_grid_controls,
    defender_survival_payoff,
    optimize_defender_survival_control,
    solve_full_state_hji_grid,
    hji_value,
    lyapunov_accel,
    lyapunov_guidance,
    mip_dp_intercept_plan,
    mip_sectors,
    optimize_encircle_positions,
    relative_range_closure,
    solve_hji_pursuit_table_2d,
)
from .game_definition import GameDefinition, make_scenario_game
from .intent_engine import critical_state_scores, select_local_intent, select_intents_for_assignments
from .manager import DecisionLayerManager
from .types import (
    CONSENSUS_STATES,
    DISCRETE_INTENTS,
    AgentSnapshot,
    ConsensusRecord,
    ConsensusState,
    DecisionLayerConfig,
    DiscreteIntent,
    IntentDecision,
    TargetSnapshot,
    normalize_discrete_intent,
    to_blue_intent_name,
)

__all__ = [
    "CONSENSUS_STATES",
    "DISCRETE_INTENTS",
    "AgentSnapshot",
    "ConsensusRecord",
    "ConsensusState",
    "DecisionLayerConfig",
    "DecisionLayerManager",
    "DiscreteIntent",
    "GameDefinition",
    "IntentDecision",
    "TargetSnapshot",
    "consensus_from_config",
    "critical_state_scores",
    "encirclement_objective",
    "escape_gap_and_coverage",
    "hji_optimal_controls",
    "full_state_hji_grid_controls",
    "defender_survival_payoff",
    "optimize_defender_survival_control",
    "hji_value",
    "lyapunov_accel",
    "lyapunov_guidance",
    "make_scenario_game",
    "mip_dp_intercept_plan",
    "mip_sectors",
    "normalize_discrete_intent",
    "optimize_encircle_positions",
    "relative_range_closure",
    "run_distributed_consensus",
    "select_intents_for_assignments",
    "select_local_intent",
    "solve_hji_pursuit_table_2d",
    "solve_full_state_hji_grid",
    "to_blue_intent_name",
]
