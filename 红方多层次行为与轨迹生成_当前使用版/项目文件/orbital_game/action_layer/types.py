"""Public data types for the role-neutral orbital action layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Literal, Mapping

import numpy as np


ActionBackend = Literal["rule", "open_loop", "admm_closed_loop", "auto"]
ACTION_BACKENDS = ("rule", "open_loop", "admm_closed_loop", "auto")
OpenLoopExecuteMode = Literal["first_step", "full_open_loop"]
# legacy_behavior_seed: one rule pulse then coast (historical midterm default).
# stage_target_v1: prefer explicit planned refs; else stage waypoint + desired closing.
ReferenceMode = Literal["legacy_behavior_seed", "stage_target_v1"]
REFERENCE_MODES = ("legacy_behavior_seed", "stage_target_v1")
# cw: linear Clohessy–Wiltshire regression backend
# twobody: nonlinear two-body enters prediction / linearization / execution
# twobody_validate: optimise on CW, residual-check with two-body (legacy)
DynamicsBackend = Literal["cw", "twobody", "twobody_validate"]
PerturbationModel = Literal["none", "j2", "constant_drag", "j2_plus_drag", "multisource"]


@dataclass(frozen=True)
class ActionCraftState:
    """Current six-dimensional state and remaining delta-v budget."""

    state: np.ndarray
    fuel: float


@dataclass(frozen=True)
class ActionLayerInput:
    """A complete, colour-independent action optimisation problem.

    Controls are three-dimensional delta-v impulses.  Each linear model must
    therefore use ``B_dv`` semantics rather than acceleration semantics.
    Reference trajectories contain ``horizon + 1`` six-dimensional states;
    opponent trajectories contain positions only and are treated as moving
    avoidance obstacles (exogenous prediction → not a Nash claim).  The
    target/HVT must not be included as an opponent.

    Optional score / intent fields default safely so existing callers that
    construct only the original required fields remain valid.
    """

    controlled: Mapping[str, ActionCraftState]
    linear_models: Mapping[str, Mapping[str, np.ndarray]]
    reference_trajectories: Mapping[str, np.ndarray]
    opponent_trajectories: Mapping[str, np.ndarray]
    comm_neighbors: Mapping[str, tuple[str, ...]]
    rule_actions: Mapping[str, np.ndarray]
    assignments: Mapping[str, str]
    intents: Mapping[str, str]
    dt: float
    time_fraction: float
    opponent_maneuver_score: float
    max_impulse: float
    max_range: float
    safety_distance: float
    opponent_clearance: float
    epoch_time_s: float = 0.0
    # --- optional contract extensions (defaults preserve callers) ---
    intent_parameters: Mapping[str, Mapping] = field(default_factory=dict)
    decision_payoffs: Mapping[str, float] = field(default_factory=dict)
    prediction_error_score: float = 0.0
    covariance_score: float = 0.0
    # 1 = good connectivity; default 1 keeps auto on the legacy time/maneuver path
    comm_connectivity_score: float = 1.0
    open_loop_kkt_score: float = 0.0
    fuel_risk_score: float = 0.0
    terminal_risk_score: float = 0.0
    # C3 Nash validation: optional blue decision variables / mode flag.
    nash_validation_mode: bool = False
    blue_players: Mapping[str, ActionCraftState] = field(default_factory=dict)
    blue_linear_models: Mapping[str, Mapping[str, np.ndarray]] = field(default_factory=dict)
    blue_reference_trajectories: Mapping[str, np.ndarray] = field(default_factory=dict)
    blue_intents: Mapping[str, str] = field(default_factory=dict)
    # Explicit roles and pair targets for the opt-in three-scene joint game.
    blue_roles: Mapping[str, str] = field(default_factory=dict)
    blue_target_ids: Mapping[str, str] = field(default_factory=dict)
    joint_role_model: bool = False
    # Optional state estimate available immediately before execution.  Planning
    # remains anchored at ``controlled[*].state``; a different measurement is
    # what makes the returned feedback law act on the live control path.
    execution_measurement_states: Mapping[str, np.ndarray] = field(default_factory=dict)
    capture_radius: float = 200.0
    # Rule execution safety can include frozen retired red craft as obstacles
    # with the red/red distance, distinct from red/blue interception distance.
    opponent_clearances: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ActionLayerConfig:
    """Numerical and automatic-switch settings used by both solvers."""

    backend: ActionBackend = "auto"
    horizon: int = 5
    state_track_w: float = 10.0
    velocity_track_w: float = 0.002
    control_effort_w: float = 0.005
    behavior_seed_w: float = 0.20
    opponent_clearance_w: float = 1.5
    # Opt-in reference construction for midterm capture repair. Default keeps
    # the historical "one rule pulse then coast" local seed used by 2026-10-03.
    reference_mode: ReferenceMode = "legacy_behavior_seed"
    # Bump when objective composition changes so midterm plan/feedback caches miss.
    # stage_tgo_velocity_v1: q_v = q_p*T_go^2 (historical C2; near T_go=0 can erase q_v).
    # stage_tgo_qv_floor_v1: q_v = max(q_v0, q_p*T_go^2); T_go frozen at solve time;
    # relative closing rate only; wait/hold/arrive/zero-closing keep baseline q_v0.
    # Per-frame distance/speed are NOT part of the discrete cache signature.
    objective_version: str = "legacy_v1"
    # Known rule rollout is conditional on nominal red motion, not omniscience.
    opponent_prediction: str = "first_pulse_coast"

    # Phase-4 open-loop: default horizon 1 preserves red_offense H1 path
    open_loop_horizon: int = 1
    open_loop_execute_mode: OpenLoopExecuteMode = "first_step"
    dynamics_backend: DynamicsBackend = "cw"
    # When True, closed-loop LQ linearization uses CW STM while rollout /
    # execution still use twobody (keeps formal E2E on twobody dynamics).
    twobody_linearize_with_cw: bool = True

    # C2 physical perturbations (SI): see dynamics.perturbations
    perturbation_model: PerturbationModel = "none"
    j2_coefficient: float = 1.08263e-3
    earth_radius_m: float = 6.378137e6
    drag_accel_mps2: float = 0.0
    j2_scale: float = 1.0
    celestial_parameters: dict = field(default_factory=dict)
    prediction_epoch_s: float = 0.0  # Runtime planning epoch; runner supplies ActionLayerInput.epoch_time_s.
    mean_motion: float = 0.0011  # rad/s; used by twobody / J2 when A-extraction fails

    open_loop_alm_outer_iters: int = 2
    open_loop_newton_iters: int = 2
    open_loop_newton_tol: float = 1.0e-4
    open_loop_newton_damping: float = 0.55
    open_loop_rho_init: float = 4.0
    open_loop_rho_scale: float = 2.0
    open_loop_rho_max: float = 64.0
    open_loop_fd_eps: float = 1.0e-4
    # Agents above this count → approximate / block-decomposed path naming
    open_loop_strict_nash_max_agents: int = 3

    # The relative-trajectory ADMM enforces the delta-v cap in its projection
    # step, so the control/dynamics splitting residuals are real and the
    # iteration needs a converging penalty and budget. rho must start at or
    # below admm_rho_max — an initial rho above the cap forces an immediate
    # discontinuous clamp on the first adaptive step and destabilises duals.
    admm_max_iter: int = 400
    admm_rho: float = 16.0
    # Separate from open_loop_rho_max so the two solvers cannot silently clamp
    # each other. Must be >= admm_rho.
    admm_rho_max: float = 128.0
    admm_threshold: float = 3.5e-2
    scp_iterations: int = 2
    # Nonlinear re-linearization trust region (m/s of Δv), used only when the
    # dynamics are two-body and the linearization is not replaced by CW.
    scp_trust_radius_mps: float = 0.35
    scp_linearization_tol: float = 1.0e-2
    # Execution keep-out is this scale times safety_distance. The optimizer
    # uses the same product. A silent 1.15 inflation is not allowed.
    execution_keepout_scale: float = 1.0
    safety_feasibility_tol_m: float = 1e-6
    fuel_avoid_reserve_steps: int = 10
    execution_coast_lookahead: int = 1
    enable_rule_execution_safety: bool = False
    enable_action_context_reset: bool = False
    open_loop_offline_optimality: bool = False
    open_loop_offline_checkpoint_dir: str | None = None
    # C4 iterative linearization outer loops (closed-loop)
    iterative_linearization_iters: int = 2
    line_search_max_iters: int = 6
    line_search_alpha_min: float = 0.05

    # Phase-5 robust / consensus defaults (off or mild → no acceptance break)
    process_noise_pos: float = 1.0e2
    process_noise_vel: float = 1.0e-2
    robust_kappa: float = 1.0
    enable_edge_consensus: bool = True
    enable_covariance: bool = True
    # C7 / C8 ablation hooks
    enable_slack_variables: bool = True
    # Opt-in soft state-constraint relaxation for the cooperative state/control
    # validation model.  The slack is an actual nonnegative decision variable.
    enable_soft_constraint_slack: bool = False
    slack_penalty: float = 25.0
    covariance_cost_w: float = 0.05
    chance_constraint_prob: float = 0.95
    # Exact coupled-feedback validation: propagate the full joint covariance
    # (including cross-player blocks) and place its radial uncertainty margin
    # inside shared separation constraints.
    enable_interactive_covariance: bool = False
    interactive_covariance_correlation: float = 0.15

    # C3 / C5 / C6 algorithm-body switches
    enable_open_loop_nash: bool = True
    enable_feedback_gne: bool = True
    enable_relative_admm: bool = True
    # Opt-in while the cooperative state/control formulation is validated.
    # Legacy experiments keep their original model and numerical thresholds.
    relative_admm_formulation: str = "relative_legacy"
    split_admm_rho: float = 1.0
    split_admm_max_iter: int = 8000
    split_admm_tol: float = 1e-7
    split_admm_certificate_tol: float = 1e-5
    split_eliminate_redundant: bool = True
    split_over_relaxation: float = 1.6
    split_residual_balance: float = 2.0
    split_warm_duals: bool = True
    split_state_projection: str = "constraint_endpoints"
    # Independent central reference is expensive and does not control the craft.
    # Enable explicitly in algorithm evidence; absence is not an optimality pass.
    enable_centralized_audit: bool = False
    relative_admm_adaptive_rho: bool = True
    relative_admm_over_relaxation: float = 1.5
    open_loop_nash_br_tol: float = 5.0e-2
    # C3 derivative / certificate numerics (central differences).
    open_loop_nash_fd_eps: float = 1.0e-6
    open_loop_jac_eps: float = 1.0e-3
    open_loop_stationarity_tol: float = 1.0e-4
    # C5: exact joint-state coupled feedback Nash instead of heuristic Q inflation.
    enable_exact_coupled_gne: bool = False
    # Validation-only neighbour-consensus ADMM on the *same* C5 stage equations.
    enable_distributed_coupled_gne: bool = False
    coupled_gne_admm_formulation: str = "control_gain"
    coupled_gne_communication_edges: tuple[tuple[str, str], ...] | None = None
    coupled_gne_admm_penalty: float = 1.0
    coupled_gne_admm_tol: float = 1.0e-7
    coupled_gne_admm_max_iters: int = 2000
    coupled_gne_max_iters: int = 60
    coupled_gne_tol: float = 1.0e-10
    coupled_gne_shared_rho: float = 1.0e3
    coupled_gne_disturbance_steps: int = 6
    coupled_gne_escape_standoff_factor: float = 1.05
    # Disturbance magnitude as a fraction of per-step control authority, so the
    # multi-step validation asks a question the policy can actually answer.
    coupled_gne_disturbance_authority_fraction: float = 0.25
    # Formal joint-game validation (separate from red-opt / blue-rule delivery).
    # When True, blue defenders+HVT are decision variables for open-loop Nash.
    joint_nash_validation_mode: bool = False
    # Midterm joint admm_closed_loop solver: "coupled_riccati_v1" (historical
    # unconstrained Riccati path) or "constrained_feedback_nash_v1" (two-cycle
    # pulse/fuel constrained stagewise feedback Nash, joint_constrained_feedback_nash).
    joint_feedback_mode: str = "coupled_riccati_v1"
    # Midterm red-only admm_closed_loop execution/verification of the constrained
    # feedback policy: "legacy_v1" (historical), "unified_local_v1" (check uses
    # the executed mapping, +/- perturbations, active-set and base-point checks),
    # "unified_local_exact_v1" (adds remaining-stage exact policy evaluation).
    red_feedback_execution: str = "legacy_v1"
    # When True, run feedback GNE certificate path (C5 evidence). Delivery may
    # keep enable_feedback_gne False for speed without claiming C5 coverage.
    feedback_gne_validation_mode: bool = False

    auto_motion_low: float = 0.18
    auto_motion_high: float = 0.42
    auto_closed_loop_fraction: float = 0.55
    auto_hysteresis: float = 0.03

    def validate(self) -> None:
        if self.coupled_gne_admm_formulation not in ("control_gain", "state_control"):
            raise ValueError("unknown coupled_gne_admm_formulation")
        if self.opponent_prediction not in ("first_pulse_coast", "known_rule"):
            raise ValueError("unknown opponent_prediction")
        if self.opponent_prediction == "known_rule" and self.dynamics_backend != "cw" and not (
            self.dynamics_backend == "twobody" and not self.twobody_linearize_with_cw):
            raise ValueError("known_rule requires CW execution or consistent nonlinear two-body execution")
        if self.relative_admm_formulation not in ("relative_legacy", "state_control"):
            raise ValueError("unknown relative_admm_formulation")
        if self.split_admm_max_iter < 1 or any(not np.isfinite(v) or v <= 0 for v in
            (self.split_admm_rho, self.split_admm_tol, self.split_admm_certificate_tol)):
            raise ValueError("invalid state/control ADMM iteration settings")
        if not np.isfinite(self.split_over_relaxation) or not 0 < self.split_over_relaxation < 2:
            raise ValueError("split_over_relaxation must lie strictly between 0 and 2")
        if not np.isfinite(self.split_residual_balance) or self.split_residual_balance <= 1:
            raise ValueError("split_residual_balance must exceed 1")
        if self.split_state_projection not in ("coordinates","constraint_endpoints"):
            raise ValueError("invalid split_state_projection")
        if self.relative_admm_formulation == "state_control" and (
            self.enable_covariance or self.enable_feedback_gne or self.enable_exact_coupled_gne
            or self.feedback_gne_validation_mode or not self.enable_slack_variables):
            raise ValueError("state_control requires auxiliaries enabled and covariance/feedback GNE disabled")
        if self.backend not in ACTION_BACKENDS:
            raise ValueError(
                f"control backend must be one of {', '.join(ACTION_BACKENDS)}, got {self.backend!r}"
            )
        if self.horizon < 1:
            raise ValueError("action-layer horizon must be positive")
        if self.open_loop_horizon < 1:
            raise ValueError("open_loop_horizon must be positive")
        if self.open_loop_execute_mode not in ("first_step", "full_open_loop"):
            raise ValueError(
                "open_loop_execute_mode must be 'first_step' or 'full_open_loop'"
            )
        if self.dynamics_backend not in ("cw", "twobody", "twobody_validate"):
            raise ValueError(
                "dynamics_backend must be 'cw', 'twobody', or 'twobody_validate'"
            )
        if self.perturbation_model not in ("none", "j2", "constant_drag", "j2_plus_drag", "multisource"):
            raise ValueError("invalid perturbation_model")
        if self.perturbation_model=="multisource":
            if self.dynamics_backend!="twobody" or self.twobody_linearize_with_cw:
                raise ValueError("multisource requires actual nonlinear twobody optimization and execution")
            from orbital_game.dynamics.perturbations import PerturbationConfig
            allowed={"ephemeris","integration_step_s","srp_area_mass_m2_kg","srp_cr","solar_pressure_n_m2","sun_radius_m"}
            if set(self.celestial_parameters)-allowed:raise ValueError("unsupported celestial parameter")
            PerturbationConfig(model="multisource",j2=self.j2_coefficient,earth_radius_m=self.earth_radius_m,
                j2_scale=self.j2_scale,drag_accel_mps2=self.drag_accel_mps2,epoch_seconds=self.prediction_epoch_s,**self.celestial_parameters)
        if self.drag_accel_mps2 < 0.0:
            raise ValueError("drag_accel_mps2 must be non-negative")
        if self.open_loop_alm_outer_iters < 1 or self.open_loop_newton_iters < 1:
            raise ValueError("open-loop iteration counts must be positive")
        if self.admm_max_iter < 1 or self.scp_iterations < 1:
            raise ValueError("ADMM/SCP iteration counts must be positive")
        if self.admm_rho <= 0.0 or self.admm_threshold <= 0.0:
            raise ValueError("ADMM rho and threshold must be positive")
        if self.execution_keepout_scale <= 0.0:
            raise ValueError("execution_keepout_scale must be positive")
        if not np.isfinite(self.safety_feasibility_tol_m) or self.safety_feasibility_tol_m < 0:
            raise ValueError("safety_feasibility_tol_m must be finite and nonnegative")
        if self.fuel_avoid_reserve_steps < 0:
            raise ValueError("fuel_avoid_reserve_steps must be non-negative")
        if self.execution_coast_lookahead < 1:
            raise ValueError("execution_coast_lookahead must be positive")
        for option in ('enable_rule_execution_safety','enable_action_context_reset','open_loop_offline_optimality'):
            if type(getattr(self,option)) is not bool:
                raise ValueError(option+' must be boolean')
        if self.scp_trust_radius_mps <= 0.0 or self.scp_linearization_tol <= 0.0:
            raise ValueError("SCP trust radius and linearization tolerance must be positive")
        if float(self.admm_rho) > float(self.admm_rho_max) + 1.0e-15:
            raise ValueError(
                f"admm_rho ({self.admm_rho}) must be <= admm_rho_max ({self.admm_rho_max})"
            )
        if self.process_noise_pos < 0.0 or self.process_noise_vel < 0.0:
            raise ValueError("process noise values must be non-negative")
        if self.robust_kappa < 0.0:
            raise ValueError("robust_kappa must be non-negative")
        if self.slack_penalty < 0.0:
            raise ValueError("slack_penalty must be non-negative")
        if self.covariance_cost_w < 0.0:
            raise ValueError("covariance_cost_w must be non-negative")
        if not -0.99 < self.interactive_covariance_correlation < 0.99:
            raise ValueError("interactive covariance correlation must lie in (-0.99, 0.99)")
        if not 0.5 < self.chance_constraint_prob < 1.0:
            raise ValueError("chance_constraint_prob must lie in (0.5, 1)")
        if not np.isfinite(self.behavior_seed_w) or self.behavior_seed_w < 0.0:
            raise ValueError("behavior_seed_w must be finite and non-negative")
        if self.reference_mode not in REFERENCE_MODES:
            raise ValueError(
                f"reference_mode must be one of {', '.join(REFERENCE_MODES)}, got {self.reference_mode!r}"
            )
        if not isinstance(self.objective_version, str) or not self.objective_version:
            raise ValueError("objective_version must be a non-empty string")
        if self.red_feedback_execution not in ("legacy_v1", "unified_local_v1", "unified_local_exact_v1"):
            raise ValueError("unknown red_feedback_execution")


@dataclass
class ActionLayerResult:
    """Executable first-step commands plus auditable solver evidence."""

    actions_dv: Dict[str, np.ndarray]
    requested_backend: str
    resolved_backend: str
    planned_states: Dict[str, np.ndarray] = field(default_factory=dict)
    planned_controls: Dict[str, np.ndarray] = field(default_factory=dict)
    diagnostics: Dict[str, object] = field(default_factory=dict)
    fallback_reason: str | None = None
