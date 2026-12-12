"""Faction-agnostic preference-coalition task layer.

Reuses concepts from ``blue_task_allocation``, ``blue_task_fuel_time``, and
``blue_comm_topology`` without coupling to a coloured environment.
"""

from .auction import (
    coalition_characteristic_value,
    compare_baselines,
    individual_utility,
    run_centralized_oracle_auction,
    run_consistent_auction,
    run_preference_auction,
)
from .fuel_time import (
    TransferCandidate,
    TransferPlan,
    agent_fuel_time_cost,
    coalition_fuel_time_cost,
    compare_cw_twobody_error,
    evaluate_time_window,
    min_fuel_single_pulse,
    propagate_target,
    scan_time_fuel_window,
    wrap_blue_coalition_fuel_time_cost,
)
from .manager import ReallocationEvent, TaskLayerManager
from .topology import build_comm_graph, is_connected, is_fully_connected
from .types import (
    AgentSpec,
    AuctionMessage,
    CommConfig,
    CommMode,
    HVTSpec,
    LocalAuctionState,
    TaskAssignmentResult,
    TaskLayerConfig,
    WinnerRecord,
)
from .distributed_auction import (
    agent_update,
    arbitration_key,
    graph_diameter,
    marginal_contributions,
    max_unilateral_gain_for_view,
    prefers_incoming,
    run_distributed_preference_auction,
)

__all__ = [
    "AgentSpec",
    "AuctionMessage",
    "CommConfig",
    "CommMode",
    "HVTSpec",
    "LocalAuctionState",
    "ReallocationEvent",
    "TaskAssignmentResult",
    "TaskLayerConfig",
    "TaskLayerManager",
    "TransferCandidate",
    "TransferPlan",
    "WinnerRecord",
    "agent_fuel_time_cost",
    "agent_update",
    "arbitration_key",
    "build_comm_graph",
    "coalition_characteristic_value",
    "coalition_fuel_time_cost",
    "compare_baselines",
    "compare_cw_twobody_error",
    "evaluate_time_window",
    "graph_diameter",
    "individual_utility",
    "is_connected",
    "is_fully_connected",
    "marginal_contributions",
    "max_unilateral_gain_for_view",
    "min_fuel_single_pulse",
    "prefers_incoming",
    "propagate_target",
    "run_centralized_oracle_auction",
    "run_consistent_auction",
    "run_distributed_preference_auction",
    "run_preference_auction",
    "scan_time_fuel_window",
    "wrap_blue_coalition_fuel_time_cost",
]
