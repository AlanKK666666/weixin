"""Public data types for the faction-agnostic orbital task layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np


CommMode = Literal["full", "chain", "radius", "disconnected_pair"]
ConvergenceState = Literal["running", "local_stable", "component_converged", "timeout"]


@dataclass
class HVTSpec:
    """High-value target specification (faction-agnostic)."""

    hvt_id: str
    position: np.ndarray
    velocity: np.ndarray
    value: float = 1.0
    resource_demand: int = 1
    alive: bool = True
    combat_capability: float = 1.0
    damage_probability: float = 0.85
    weapon_transfer_demand: float = 1.0
    mission_urgency: float = 1.0

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=np.float64).reshape(3)
        self.velocity = np.asarray(self.velocity, dtype=np.float64).reshape(3)
        self.mission_urgency = float(np.clip(float(self.mission_urgency), 1.0, 3.0))


@dataclass
class AgentSpec:
    """Attacker / allocator agent specification (faction-agnostic)."""

    agent_id: str
    position: np.ndarray
    velocity: np.ndarray
    fuel: float = 100.0
    alive: bool = True
    combat_capability: float = 1.0

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=np.float64).reshape(3)
        self.velocity = np.asarray(self.velocity, dtype=np.float64).reshape(3)


@dataclass
class CommConfig:
    """Communication topology settings for the auction neighborhood."""

    mode: CommMode = "full"
    radius_m: float = 50_000.0
    expand_radius: bool = False


@dataclass
class TaskLayerConfig:
    """Auction / benefit hyperparameters."""

    max_auction_iters: int = 48
    # Explicit opt-in; old evidence retains its original engineering objective.
    utility_model: str = "legacy_engineering"
    contract_k1: float = 1.0
    contract_k2: float = 0.02
    contract_infeasible_penalty: float = 1.0e12
    damage_rate: float = 0.85
    transfer_cost_per_km: float = 0.12
    fuel_time_scale: float = 0.05
    seed: int = 42
    demand_penalty: float = 1.0
    fuel_time_weight: float = 0.02
    fuel_time_window_steps: int = 8
    dt: float = 10.0
    max_dv: float = 5.0
    reallocate_value_eps: float = 1.0e-3
    reallocate_pos_jump_m: float = 500.0
    # Distributed auction: consecutive stable rounds required for local stability.
    stable_rounds_required: int = 3
    unilateral_gain_tol: float = 1.0e-9
    # A1/A2 dynamics + transfer window
    dynamics_backend: str = "cw"  # "cw" | "twobody"
    perturbation_model: str = "none"
    perturbation_j2_scale: float = 1.0
    perturbation_j2_coefficient: float = 1.08263e-3
    perturbation_earth_radius_m: float = 6.378137e6
    perturbation_drag_accel_mps2: float = 0.0
    celestial_parameters: dict = field(default_factory=dict)
    epoch_time_s: float = 0.0
    mean_motion: float = 0.001108
    transfer_t_min_sec: float = 10.0
    transfer_t_max_sec: float = 80.0
    transfer_window_grid: int = 8
    terminal_pos_tol_m: float = 80.0
    terminal_vel_tol_mps: float = 0.8
    # A4 feature weights
    capability_weight: float = 0.35
    damage_weight: float = 1.0
    speed_penalty_per_mps: float = 0.05
    weapon_demand_weight: float = 0.5
    # A5 perturbation budget
    enable_orbit_perturbation_budget: bool = True
    orbit_perturbation_step_max_m: float = 200.0
    orbit_perturbation_cumulative_max_m: float = 800.0
    reallocate_fuel_eps: float = 5.0
    reallocate_speed_eps: float = 0.2
    reallocate_capability_eps: float = 0.05
    reallocate_utility_eps: float = 0.05


@dataclass(frozen=True)
class WinnerRecord:
    """Local knowledge about one agent's claimed assignment."""

    target_id: str
    bid_value: float
    version: int
    switch_count: int
    random_token: float
    source_id: str  # who originated / last authored this claim


@dataclass
class AuctionMessage:
    """Explicit neighbor message for distributed preference auction."""

    sender_id: str
    receiver_id: str  # neighbor id; broadcast is expanded to edges by the router
    round_id: int
    target_id: str
    bidder_id: str  # agent whose assignment is being claimed/relayed
    bid_value: float
    winner_id: str  # same as bidder_id for self-assignment claims
    version: int
    switch_count: int
    random_token: float


@dataclass
class LocalAuctionState:
    """Per-agent local auction state (no shared global assignment)."""

    agent_id: str
    local_assignment_view: Dict[str, str] = field(default_factory=dict)
    local_bid_table: Dict[str, float] = field(default_factory=dict)
    local_winner_table: Dict[str, WinnerRecord] = field(default_factory=dict)
    version: int = 0
    switch_count: int = 0
    random_token: float = 0.0
    last_received_round: int = -1
    convergence_state: ConvergenceState = "running"
    stable_streak: int = 0
    pending_new_message: bool = False


@dataclass
class TaskAssignmentResult:
    """Complete auction outcome plus optional baseline comparisons."""

    assignment: Dict[str, str] = field(default_factory=dict)
    coalitions: Dict[str, List[str]] = field(default_factory=dict)
    coalition_values: Dict[str, float] = field(default_factory=dict)
    individual_utilities: Dict[str, float] = field(default_factory=dict)
    auction_rounds: int = 0
    switch_counts: Dict[str, int] = field(default_factory=dict)
    random_tokens: Dict[str, float] = field(default_factory=dict)
    converged: bool = False
    communication_graph: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    demand_mismatch: Dict[str, float] = field(default_factory=dict)
    total_benefit: float = 0.0
    baseline_comparisons: Optional[Dict[str, Dict[str, float]]] = None
    # Distributed auction diagnostics (computed from real message traffic).
    message_rounds: int = 0
    messages_sent: int = 0
    messages_received: int = 0
    stale_messages_rejected: int = 0
    conflict_resolutions: int = 0
    multi_hop_deliveries: int = 0
    local_view_changes: int = 0
    assignment_changes: int = 0
    global_converged: bool = False
    component_convergence: Dict[str, bool] = field(default_factory=dict)
    max_unilateral_gain: float = 0.0
    convergence_reason: str = ""
    local_views: Dict[str, Dict[str, str]] = field(default_factory=dict)
    hop_trace: List[Dict[str, object]] = field(default_factory=list)
    reallocation_reason: str = ""
    marginal_contributions: Dict[str, Dict[str, float]] = field(default_factory=dict)
    assignment_origin: str = "distributed_preference_auction"
    pre_intervention_assignment: Dict[str, str] = field(default_factory=dict)
    intervention_changes: int = 0
    # A forced full-coverage assignment is not a positive-utility preference
    # equilibrium.  These fields make that distinction visible to callers.
    preference_feasible: bool = True
    nonpositive_preference_agents: List[str] = field(default_factory=list)
    message_trace: List[Dict[str, object]] = field(default_factory=list)
