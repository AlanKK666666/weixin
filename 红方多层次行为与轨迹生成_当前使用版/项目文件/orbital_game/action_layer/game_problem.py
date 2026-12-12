"""Camp-agnostic multi-player orbital game problem for C3/C5/C6 solvers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np

from .types import ActionCraftState, ActionLayerConfig, ActionLayerInput

Team = Literal["red", "blue"]
ScenarioMode = Literal["intercept", "pursuit", "encircle"]
DynamicsBackend = Literal["cw", "twobody"]


@dataclass(frozen=True)
class PlayerSpec:
    """One decision-making spacecraft in the game."""

    id: str
    team: Team
    state: np.ndarray
    fuel: float
    max_impulse: float
    role: str = "attacker"
    track_w: float = 10.0
    escape_w: float = 0.0
    # When set, overrides GameProblem.velocity_track_w for this player only.
    # Used by stage_tgo_* velocity-scale objectives (frozen at solve time).
    velocity_track_w: Optional[float] = None
    A: Optional[np.ndarray] = None
    B: Optional[np.ndarray] = None
    reference: Optional[np.ndarray] = None
    intent: str = "intercept"
    interaction_target_id: Optional[str] = None


@dataclass
class GameProblem:
    """Joint open-/closed-loop game instance (both teams may be decision vars)."""

    players: List[PlayerSpec]
    horizon: int
    dt: float
    n_mean: float = 0.0011
    dynamics_backend: DynamicsBackend = "cw"
    # When Twobody is requested but LQ uses CW linearization, rollout inside
    # ADMM/Nash must follow CW so residuals stay consistent. Diagnostics still
    # report ``dynamics_backend`` as the requested model.
    optimization_dynamics: Optional[str] = None
    perturbation: object | None = None
    safety_distance: float = 500.0
    capture_radius: float = 200.0
    ring_radius_m: Optional[float] = None
    opponent_clearance: float = 400.0
    max_range: float = 5.0e4
    control_effort_w: float = 0.005
    velocity_track_w: float = 0.002
    comm_graph: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    scenario_mode: ScenarioMode = "intercept"
    linear_models: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)
    references: Dict[str, np.ndarray] = field(default_factory=dict)
    rule_actions: Dict[str, np.ndarray] = field(default_factory=dict)
    fixed_opponent_trajectories: Dict[str, np.ndarray] = field(default_factory=dict)
    role_cost_model: str = "legacy"
    # "i->j" -> (weight, target_rel); when set, sub-games built at later states
    # keep the solve-time pair targets instead of recomputing them.
    frozen_interaction_targets: Dict[str, Tuple[float, np.ndarray]] = field(default_factory=dict)
    # Per-player freeze record for stage_tgo_* velocity-scale objectives.
    objective_scale_diagnostics: Dict[str, dict] = field(default_factory=dict)

    def freeze_interactions(self) -> Dict[str, Tuple[float, np.ndarray]]:
        frozen: Dict[str, Tuple[float, np.ndarray]] = {}
        for p in self.players:
            for q in self.players:
                if q.id == p.id:
                    continue
                pair = self.interaction(p.id, q.id)
                if pair is not None:
                    frozen[f"{p.id}->{q.id}"] = (float(pair[0]), np.asarray(pair[1], dtype=float).copy())
        return frozen

    def interaction(self, craft_id: str, other_id: str) -> tuple[float, np.ndarray] | None:
        """Fixed quadratic pair target shared by open-loop and feedback solvers."""
        if self.role_cost_model != "three_scene_v1":
            return None
        if self.frozen_interaction_targets:
            frozen = self.frozen_interaction_targets.get(f"{craft_id}->{other_id}")
            return None if frozen is None else (float(frozen[0]), np.asarray(frozen[1], dtype=float))
        p = self.player(craft_id)
        if p.interaction_target_id != other_id:
            return None
        if p.team == "red" or p.role == "defender":
            return 0.35 * float(p.track_w), np.zeros(3)
        if p.role == "hvt" and self.scenario_mode == "pursuit":
            other = self.player(other_id)
            rel = np.asarray(p.state[:3] - other.state[:3], dtype=float)
            norm = max(float(np.linalg.norm(rel)), 1.0e-12)
            standoff = max(norm * 1.05, float(self.safety_distance) * 1.05)
            return 0.35 * float(p.escape_w), rel / norm * standoff
        return None

    def __post_init__(self) -> None:
        if self.horizon < 1:
            raise ValueError("horizon must be positive")
        ids = [p.id for p in self.players]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate player ids")
        for p in self.players:
            if p.A is not None and p.B is not None:
                self.linear_models[p.id] = {
                    "A": np.asarray(p.A, dtype=np.float64),
                    "B": np.asarray(p.B, dtype=np.float64),
                }
            if p.reference is not None:
                self.references[p.id] = np.asarray(p.reference, dtype=np.float64)
        if not self.comm_graph:
            # Default: complete same-team graph.
            self.comm_graph = {}
            for p in self.players:
                peers = tuple(
                    q.id for q in self.players if q.id != p.id and q.team == p.team
                )
                self.comm_graph[p.id] = peers

    @property
    def ids(self) -> List[str]:
        return [p.id for p in self.players]

    @property
    def red_ids(self) -> List[str]:
        return [p.id for p in self.players if p.team == "red"]

    @property
    def blue_ids(self) -> List[str]:
        return [p.id for p in self.players if p.team == "blue"]

    def player(self, craft_id: str) -> PlayerSpec:
        for p in self.players:
            if p.id == craft_id:
                return p
        raise KeyError(craft_id)

    def control_dim(self) -> int:
        return len(self.players) * self.horizon * 3

    def pack_controls(self, sequences: Mapping[str, np.ndarray]) -> np.ndarray:
        blocks = []
        for craft_id in self.ids:
            seq = np.asarray(sequences[craft_id], dtype=np.float64).reshape(self.horizon, 3)
            blocks.append(seq.reshape(self.horizon * 3))
        return np.concatenate(blocks) if blocks else np.zeros(0, dtype=np.float64)

    def unpack_controls(self, vector: np.ndarray) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        width = self.horizon * 3
        flat = np.asarray(vector, dtype=np.float64).reshape(-1)
        for index, craft_id in enumerate(self.ids):
            block = flat[width * index : width * (index + 1)]
            out[craft_id] = block.reshape(self.horizon, 3).copy()
        return out

    def slice_player(self, craft_id: str) -> slice:
        index = self.ids.index(craft_id)
        width = self.horizon * 3
        return slice(width * index, width * (index + 1))

    def model(self, craft_id: str) -> tuple[np.ndarray, np.ndarray]:
        linear = self.linear_models[craft_id]
        return (
            np.asarray(linear["A"], dtype=np.float64),
            np.asarray(linear["B"], dtype=np.float64),
        )

    def rollout_one(self, craft_id: str, controls: np.ndarray) -> np.ndarray:
        from orbital_game.action_layer.controller import _rollout

        A, B = self.model(craft_id)
        p = self.player(craft_id)
        dynamics = str(self.optimization_dynamics or self.dynamics_backend)
        return _rollout(
            np.asarray(p.state, dtype=np.float64).reshape(6),
            controls,
            A,
            B,
            dynamics=dynamics,
            dt=float(self.dt),
            n_mean=float(self.n_mean),
            perturbation=self.perturbation,
        )

    def rollout_all(self, sequences: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        return {cid: self.rollout_one(cid, sequences[cid]) for cid in self.ids}

    def clip_sequences(self, sequences: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        from orbital_game.action_layer.controller import _clip_ball

        out: Dict[str, np.ndarray] = {}
        for craft_id in self.ids:
            p = self.player(craft_id)
            cap = max(0.0, min(float(p.max_impulse), float(p.fuel)))
            seq = np.asarray(
                [_clip_ball(pulse, cap) for pulse in sequences[craft_id]],
                dtype=np.float64,
            ).reshape(self.horizon, 3)
            total = float(np.sum(np.linalg.norm(seq, axis=1)))
            fuel = max(0.0, float(p.fuel))
            if total > fuel > 0.0:
                seq *= fuel / total
            elif fuel <= 0.0:
                seq[:] = 0.0
            out[craft_id] = seq
        return out


def build_game_problem_from_action_input(
    problem: ActionLayerInput,
    config: ActionLayerConfig,
    *,
    blue_players: Optional[Mapping[str, ActionCraftState]] = None,
    blue_linear_models: Optional[Mapping[str, Mapping[str, np.ndarray]]] = None,
    blue_references: Optional[Mapping[str, np.ndarray]] = None,
    blue_intents: Optional[Mapping[str, str]] = None,
    scenario_mode: Optional[ScenarioMode] = None,
    nash_validation_mode: bool = False,
) -> GameProblem:
    """Build a GameProblem from ActionLayerInput (+ optional blue decision vars).

    When ``nash_validation_mode`` is True and ``blue_players`` is omitted,
    opponent trajectories are materialised as blue players with CW identity
    dynamics seeded from the first two samples (for Gate-1 Nash certificates).
    """

    from orbital_game.action_layer.controller import _mean_motion, _perturbation_config

    horizon = max(1, int(getattr(config, "open_loop_horizon", config.horizon)))
    dynamics = "twobody" if str(config.dynamics_backend) == "twobody" else "cw"
    # Keep diagnostics label as requested Twobody, but optimise on CW when the
    # LQ model is CW-linearized — otherwise ADMM primal residuals stay O(1e2).
    opt_dynamics = dynamics
    if dynamics == "twobody" and bool(getattr(config, "twobody_linearize_with_cw", True)):
        opt_dynamics = "cw"
    pert_cfg = _perturbation_config(config)
    if str(pert_cfg.model)=="multisource":
        from dataclasses import replace
        pert_cfg=replace(pert_cfg,epoch_seconds=float(problem.epoch_time_s))
    pert = pert_cfg if str(pert_cfg.model) != "none" else None

    players: List[PlayerSpec] = []
    linear_models: Dict[str, Dict[str, np.ndarray]] = {}
    references: Dict[str, np.ndarray] = {}
    rules: Dict[str, np.ndarray] = {}
    n_means: list[float] = []

    obj_ver = str(getattr(config, "objective_version", "legacy_v1"))
    scale_diagnostics: Dict[str, dict] = {}
    for craft_id, craft in problem.controlled.items():
        A = np.asarray(problem.linear_models[craft_id]["A"], dtype=np.float64)
        B = np.asarray(problem.linear_models[craft_id]["B"], dtype=np.float64)
        ref = np.asarray(problem.reference_trajectories[craft_id], dtype=np.float64)
        intent = str(problem.intents.get(craft_id, "intercept"))
        params = (getattr(problem, "intent_parameters", {}) or {}).get(craft_id, {}) or {}
        v_track: Optional[float] = None
        if obj_ver in ("stage_tgo_velocity_v1", "stage_tgo_qv_floor_v1"):
            from orbital_game.action_layer.tgo_velocity_scale import (
                OBJECTIVE_VERSIONS,
                tgo_from_diagnostics,
                velocity_track_w_eff,
            )
            assert obj_ver in OBJECTIVE_VERSIONS
            diag = dict(params.get("action_reference_diagnostics") or {})
            # Prefer behavior-layer relative closing rate if diagnostics omitted it.
            if diag.get("desired_closing_speed_mps") is None and params.get(
                "desired_closing_speed_mps"
            ) is not None:
                diag["desired_closing_speed_mps"] = params.get("desired_closing_speed_mps")
            if diag.get("desired_closing_velocity") is None and params.get(
                "desired_closing_velocity"
            ) is not None:
                diag["desired_closing_velocity"] = params.get("desired_closing_velocity")
            if diag.get("target_motion_velocity") is None and params.get(
                "target_motion_velocity"
            ) is not None:
                diag["target_motion_velocity"] = params.get("target_motion_velocity")
            tgo = tgo_from_diagnostics(
                diag,
                horizon=horizon,
                dt=float(problem.dt),
                objective_version=obj_ver,
            )
            v_track, scale_diag = velocity_track_w_eff(
                track_w=float(config.state_track_w),
                safety_distance=float(problem.safety_distance),
                max_impulse=min(float(problem.max_impulse), float(params.get("behavior_control_cap_mps", problem.max_impulse))),
                dt=float(problem.dt),
                tgo=tgo,
                baseline_velocity_track_w=float(config.velocity_track_w),
                objective_version=obj_ver,
            )
            scale_diagnostics[craft_id] = scale_diag
        players.append(
            PlayerSpec(
                id=craft_id,
                team="red",
                state=np.asarray(craft.state, dtype=np.float64).reshape(6),
                fuel=max(0.0, float(craft.fuel)-float(problem.intent_parameters.get(craft_id, {}).get("fuel_reserve_mps", 0.0))),
                max_impulse=min(float(problem.max_impulse), float(problem.intent_parameters.get(craft_id, {}).get("behavior_control_cap_mps", problem.max_impulse))),
                role="attacker",
                track_w=float(config.state_track_w),
                escape_w=0.0,
                velocity_track_w=v_track,
                A=A,
                B=B,
                reference=ref,
                intent=intent,
                interaction_target_id=str(problem.assignments.get(craft_id, "")) or None,
            )
        )
        linear_models[craft_id] = {"A": A, "B": B}
        references[craft_id] = ref
        rules[craft_id] = np.asarray(problem.rule_actions[craft_id], dtype=np.float64)
        n_means.append(_mean_motion(problem, craft_id, config))

    blue_map = dict(blue_players or problem.blue_players or {})
    if blue_references is None:
        blue_references = problem.blue_reference_trajectories
    if blue_intents is None:
        blue_intents = problem.blue_intents
    if blue_linear_models is None:
        blue_linear_models = problem.blue_linear_models
    if nash_validation_mode and not blue_map:
        # Materialise exogenous opponent tracks as controllable blue players.
        for opp_id, traj in problem.opponent_trajectories.items():
            track = np.asarray(traj, dtype=np.float64)
            if track.ndim != 2 or track.shape[1] < 3:
                continue
            pos0 = track[0, :3]
            pos1 = track[min(1, len(track) - 1), :3]
            vel0 = (pos1 - pos0) / max(float(problem.dt), 1.0e-9)
            state = np.concatenate((pos0, vel0))
            # Borrow first controlled craft linear model when available.
            seed_id = next(iter(problem.controlled))
            A = np.asarray(problem.linear_models[seed_id]["A"], dtype=np.float64).copy()
            B = np.asarray(problem.linear_models[seed_id]["B"], dtype=np.float64).copy()
            ref = np.zeros((horizon + 1, 6), dtype=np.float64)
            for k in range(horizon + 1):
                idx = min(k, len(track) - 1)
                ref[k, :3] = track[idx, :3]
                if k + 1 < len(track):
                    ref[k, 3:] = (track[min(k + 1, len(track) - 1), :3] - track[idx, :3]) / max(
                        float(problem.dt), 1.0e-9
                    )
            blue_map[opp_id] = ActionCraftState(state=state, fuel=float(problem.max_impulse) * horizon)
            if blue_linear_models is None:
                blue_linear_models = {}
            blue_linear_models = dict(blue_linear_models)
            blue_linear_models[opp_id] = {"A": A, "B": B}
            if blue_references is None:
                blue_references = {}
            blue_references = dict(blue_references)
            blue_references[opp_id] = ref
            if blue_intents is None:
                blue_intents = {}
            blue_intents = dict(blue_intents)
            blue_intents.setdefault(opp_id, "escape")

    for craft_id, craft in blue_map.items():
        models = (blue_linear_models or {}).get(craft_id)
        if models is None:
            seed_id = next(iter(problem.controlled))
            A = np.asarray(problem.linear_models[seed_id]["A"], dtype=np.float64).copy()
            B = np.asarray(problem.linear_models[seed_id]["B"], dtype=np.float64).copy()
        else:
            A = np.asarray(models["A"], dtype=np.float64)
            B = np.asarray(models["B"], dtype=np.float64)
        ref = (blue_references or {}).get(craft_id)
        if ref is None:
            ref = np.zeros((horizon + 1, 6), dtype=np.float64)
            ref[:, :] = np.asarray(craft.state, dtype=np.float64).reshape(6)
        intent = str((blue_intents or {}).get(craft_id, "escape"))
        players.append(
            PlayerSpec(
                id=craft_id,
                team="blue",
                state=np.asarray(craft.state, dtype=np.float64).reshape(6),
                fuel=float(craft.fuel),
                max_impulse=float(problem.max_impulse),
                role=str(problem.blue_roles.get(craft_id, "defender")),
                track_w=float(config.state_track_w) * 0.5,
                escape_w=float(config.state_track_w),
                A=A,
                B=B,
                reference=np.asarray(ref, dtype=np.float64),
                intent=intent,
                interaction_target_id=problem.blue_target_ids.get(craft_id),
            )
        )
        linear_models[craft_id] = {"A": A, "B": B}
        references[craft_id] = np.asarray(ref, dtype=np.float64)
        rules[craft_id] = np.zeros(3, dtype=np.float64)

    # Infer scenario mode from intents if not provided.
    mode: ScenarioMode = scenario_mode or "intercept"
    if scenario_mode is None:
        intents = [str(problem.intents.get(c, "")) for c in problem.controlled]
        joined = " ".join(intents).lower()
        if any(t in joined for t in ("encircle", "encirclement", "围捕")):
            mode = "encircle"
        elif any(t in joined for t in ("pursuit", "chase", "追逃", "追击")):
            mode = "pursuit"

    ring = None
    for craft_id in problem.controlled:
        params = (getattr(problem, "intent_parameters", {}) or {}).get(craft_id, {})
        raw_ring = params.get("ring_radius_m", params.get("ring_radius"))
        if raw_ring is None:
            continue
        ring = float(raw_ring)
        break

    comm = {str(k): tuple(str(x) for x in v) for k, v in problem.comm_neighbors.items()}
    for bid in blue_map:
        comm.setdefault(bid, tuple(b for b in blue_map if b != bid))

    return GameProblem(
        players=players,
        horizon=horizon,
        dt=float(problem.dt),
        n_mean=float(np.mean(n_means) if n_means else getattr(config, "mean_motion", 0.0011)),
        dynamics_backend=dynamics,  # type: ignore[arg-type]
        optimization_dynamics=opt_dynamics,
        perturbation=pert,
        safety_distance=float(problem.safety_distance),
        capture_radius=float(getattr(problem, "capture_radius", problem.opponent_clearance * 0.5)),
        ring_radius_m=ring,
        opponent_clearance=float(problem.opponent_clearance),
        max_range=float(problem.max_range),
        control_effort_w=float(config.control_effort_w),
        velocity_track_w=float(config.velocity_track_w),
        comm_graph=comm,
        scenario_mode=mode,
        linear_models=linear_models,
        references=references,
        rule_actions=rules,
        fixed_opponent_trajectories={k: np.asarray(v, dtype=float).copy()
            for k,v in problem.opponent_trajectories.items() if k not in {p.id for p in players}},
        role_cost_model="three_scene_v1" if problem.joint_role_model else "legacy",
        objective_scale_diagnostics=scale_diagnostics,
    )


__all__ = [
    "GameProblem",
    "PlayerSpec",
    "build_game_problem_from_action_input",
]
