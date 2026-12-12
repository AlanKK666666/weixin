"""Episode runner, audit trace, and evaluation metrics for red offense."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, Union

import numpy as np

from ..action_layer import (
    ActionCraftState,
    ActionLayerConfig,
    ActionLayerController,
    ActionLayerInput,
)
from .environment import RedOffenseEnv
from .interface import (
    RedOffensePolicy,
    ReferenceState,
    delta_v_to_acceleration,
    parse_policy_input,
)
from .policies import (
    ContractLayersRedPolicy,
    compute_blue_opposition,
    create_red_policy,
    periodic_reference_state,
)
from .types import Behavior, ScenarioSpec, load_scenario, scenario_from_dict


ScenarioLike = Union[ScenarioSpec, Mapping[str, Any], str, Path]


@dataclass
class EpisodeResult:
    scenario_id: str
    behavior: str
    seed: int
    outcome: str
    steps: int
    duration_s: float
    metrics: Dict[str, Any]
    history: List[Dict[str, Any]]
    events: List[Dict[str, Any]]
    decision_history: List[Dict[str, Any]]
    reference_trajectory: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable representation without losing trace keys."""

        return _jsonable(
            {
                "scenario_id": self.scenario_id,
                "behavior": self.behavior,
                "seed": self.seed,
                "outcome": self.outcome,
                "steps": self.steps,
                "duration_s": self.duration_s,
                "metrics": self.metrics,
                "history": self.history,
                "events": self.events,
                "decision_history": self.decision_history,
                "reference_trajectory": self.reference_trajectory,
            }
        )


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.astype(float).tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _coerce_scenario(value: ScenarioLike) -> ScenarioSpec:
    if isinstance(value, ScenarioSpec):
        return value
    if isinstance(value, Mapping):
        return scenario_from_dict(value)
    return load_scenario(value)


def _reference_for_time(scenario: ScenarioSpec, time_s: float) -> Optional[dict]:
    if scenario.behavior is Behavior.NOMINAL_HOLD:
        return {"position": np.zeros(3), "velocity": np.zeros(3),
                "acceleration": np.zeros(3), "phase": None}
    if scenario.behavior is not Behavior.ORBIT_HOLD:
        return None
    assert scenario.periodic_reference is not None
    return periodic_reference_state(scenario.periodic_reference, time_s)


def _coerce_reference(
    craft_id: str,
    red_output,
    inp,
) -> ReferenceState:
    """Accept the typed interface while keeping old custom policies usable."""

    reference = red_output.reference_states.get(craft_id)
    if reference is not None:
        return reference
    meta = red_output.meta.get(craft_id, {})
    return ReferenceState(
        target_id=str(red_output.assignments.get(craft_id, inp.hvt.craft_id)),
        intent=str(red_output.behavior_labels.get(craft_id, "red_attack")),
        position=np.asarray(
            meta.get("reference_position", inp.hvt.position), dtype=np.float64
        ).reshape(3),
        velocity=np.asarray(
            meta.get("reference_velocity", inp.hvt.velocity), dtype=np.float64
        ).reshape(3),
        acceleration=np.asarray(
            meta.get("reference_acceleration", np.zeros(3)), dtype=np.float64
        ).reshape(3),
        phase=meta.get("phase"),
        metadata={
            key: value
            for key, value in meta.items()
            if key
            not in {
                "target_id",
                "behavior",
                "reference_position",
                "reference_velocity",
                "reference_acceleration",
                "phase",
            }
        },
    )


def _reference_trajectory(reference: ReferenceState, horizon: int, dt: float) -> np.ndarray:
    planned=reference.metadata.get("planned_reference_trajectory")
    if planned is not None:
        if abs(float(reference.metadata.get("planned_reference_dt_s",dt))-dt)>1e-9:
            raise ValueError("planned reference sample interval differs from execution dt")
        states=np.asarray(planned,dtype=float)
        if states.ndim!=2 or states.shape[1]!=6 or not len(states) or not np.all(np.isfinite(states)):
            raise ValueError("planned reference must contain finite six-state samples")
        result=states[:horizon+1].copy()
        while len(result)<horizon+1:
            last=result[-1].copy();last[:3]+=last[3:]*dt
            result=np.vstack((result,last))
        return result
    result = np.zeros((horizon + 1, 6), dtype=np.float64)
    for step in range(horizon + 1):
        elapsed = float(step) * float(dt)
        result[step, :3] = (
            reference.position
            + reference.velocity * elapsed
            + 0.5 * reference.acceleration * elapsed * elapsed
        )
        result[step, 3:] = reference.velocity + reference.acceleration * elapsed
    return result


def _behavior_seed_trajectory(
    state: np.ndarray,
    first_delta_v: np.ndarray,
    *,
    A: np.ndarray,
    B: np.ndarray,
    horizon: int,
) -> np.ndarray:
    """Turn the behavior command into the executable local reference it implies.

    The behavior policy is evaluated again on the next environment step, so its
    current impulse is applied once and the remaining local horizon coasts.
    This prevents a short-horizon position target from erasing an intentional
    braking or lateral command before execution.
    """

    result = np.zeros((horizon + 1, 6), dtype=np.float64)
    result[0] = np.asarray(state, dtype=np.float64).reshape(6)
    command = np.asarray(first_delta_v, dtype=np.float64).reshape(3)
    for step in range(horizon):
        pulse = command if step == 0 else np.zeros(3, dtype=np.float64)
        result[step + 1] = A @ result[step] + B @ pulse
    return result


# Phases that must keep intentional seed semantics (wait / hold / zero-cap).
_STAGE_SEED_PHASES = frozenset({"waiting_wave"})
_STAGE_SEED_INTENTS = frozenset({"hold"})


def _stage_target_trajectory(
    reference: ReferenceState,
    state: np.ndarray,
    first_delta_v: np.ndarray,
    *,
    A: np.ndarray,
    B: np.ndarray,
    horizon: int,
    dt: float,
) -> tuple[np.ndarray, dict]:
    """Build an opt-in stage reference without erasing wait/brake/lateral seeds.

    Prefer an explicit planned trajectory. Otherwise propagate the behavior
    waypoint with its *motion* velocity while tracking the craft's desired
    closing velocity as the velocity objective. Waiting/hold still use the
    one-pulse-then-coast seed so intentional idle commands are not overwritten.
    """

    meta = dict(getattr(reference, "metadata", {}) or {})
    phase = str(meta.get("strategy_phase") or meta.get("phase") or "")
    intent = str(getattr(reference, "intent", "") or "")
    cap = float(meta.get("behavior_control_cap_mps", np.inf))
    diag = {
        "reference_source": None,
        "strategy_phase": phase or None,
        "stage_role": meta.get("stage_role"),
        "preserve_behavior_reference": bool(meta.get("preserve_behavior_reference")),
    }
    if meta.get("planned_reference_trajectory") is not None:
        traj = _reference_trajectory(reference, horizon, dt)
        diag["reference_source"] = "planned_reference_trajectory"
        return traj, diag
    if phase in _STAGE_SEED_PHASES or intent in _STAGE_SEED_INTENTS or cap <= 1.0e-12:
        traj = _behavior_seed_trajectory(state, first_delta_v, A=A, B=B, horizon=horizon)
        diag["reference_source"] = "behavior_seed_wait_or_hold"
        return traj, diag

    waypoint = np.asarray(reference.position, dtype=np.float64).reshape(3)
    motion = meta.get("target_motion_velocity")
    if motion is None:
        # Fallback: do not treat desired closing as waypoint motion.
        motion = np.zeros(3, dtype=np.float64)
    else:
        motion = np.asarray(motion, dtype=np.float64).reshape(3)
    closing = meta.get("desired_closing_velocity")
    if closing is None:
        closing = np.asarray(reference.velocity, dtype=np.float64).reshape(3)
    else:
        closing = np.asarray(closing, dtype=np.float64).reshape(3)
    accel = np.asarray(reference.acceleration, dtype=np.float64).reshape(3)
    result = np.zeros((horizon + 1, 6), dtype=np.float64)
    result[0] = np.asarray(state, dtype=np.float64).reshape(6)
    for step in range(1, horizon + 1):
        elapsed = float(step) * float(dt)
        result[step, :3] = waypoint + motion * elapsed + 0.5 * accel * elapsed * elapsed
        result[step, 3:] = closing + accel * elapsed
    coast = _behavior_seed_trajectory(
        state, np.zeros(3), A=A, B=B, horizon=horizon
    )
    # Relative closing rate from behavior (speed along LOS), never ||closing||
    # which mixes target_motion_velocity / absolute craft velocity.
    if meta.get("desired_closing_speed_mps") is not None:
        v_close = float(meta["desired_closing_speed_mps"])
    else:
        v_close = float(np.linalg.norm(closing - motion))
    diag.update(
        reference_source="stage_target_waypoint_closing",
        waypoint_distance_m=float(np.linalg.norm(waypoint - result[0, :3])),
        coast_offset_at_h_m=float(np.linalg.norm(result[horizon, :3] - coast[horizon, :3])),
        target_motion_speed_mps=float(np.linalg.norm(motion)),
        desired_closing_speed_mps=v_close,
        desired_closing_velocity=closing.copy(),
        target_motion_velocity=motion.copy(),
    )
    return result, diag


def _predict_blue_defenders(
    inp,
    blue_dv: Mapping[str, np.ndarray],
    *,
    A: np.ndarray,
    B: np.ndarray,
    horizon: int,
) -> Dict[str, np.ndarray]:
    """Predict rule-controlled defenders: first commanded impulse then coast."""

    output: Dict[str, np.ndarray] = {}
    for craft_id, defender in inp.defenders.items():
        if not defender.alive:
            continue
        states = np.zeros((horizon + 1, 6), dtype=np.float64)
        states[0] = np.concatenate((defender.position, defender.velocity))
        for step in range(horizon):
            control = (
                np.asarray(blue_dv.get(craft_id, np.zeros(3)), dtype=np.float64)
                if step == 0
                else np.zeros(3, dtype=np.float64)
            )
            states[step + 1] = A @ states[step] + B @ control
        output[craft_id] = states[:, :3]
    return output


def _blue_maneuver_score(inp) -> float:
    """Normalised blue motion intensity used by the contract phase switch."""

    alive = [*filter(lambda craft: craft.alive, inp.defenders.values())]
    hvts = inp.hvts if inp.hvts else {inp.hvt.craft_id: inp.hvt}
    alive.extend(craft for craft in hvts.values() if craft.alive)
    if not alive:
        return 0.0
    # One metre per second is the declared normalisation scale for these LVLH
    # small scenarios.  This measures opponent motion, not command saturation.
    return float(
        np.clip(
            np.mean([float(np.linalg.norm(craft.velocity)) for craft in alive]),
            0.0,
            1.0,
        )
    )


def _blue_players_for_validation(inp, config: ActionLayerConfig) -> Dict[str, ActionCraftState]:
    """Materialise blue decision variables only for joint-Nash validation runs."""

    if not bool(getattr(config, "joint_nash_validation_mode", False)):
        return {}
    out: Dict[str, ActionCraftState] = {}
    for craft in list(inp.defenders.values()) + list(
        (inp.hvts or {inp.hvt.craft_id: inp.hvt}).values()
    ):
        if not craft.alive:
            continue
        out[craft.craft_id] = ActionCraftState(
            state=np.concatenate((craft.position, craft.velocity)),
            fuel=float(craft.fuel),
        )
    return out


def _build_action_problem(
    inp,
    red_output,
    blue_dv: Mapping[str, np.ndarray],
    env: RedOffenseEnv,
    spec: ScenarioSpec,
    config: ActionLayerConfig,
    blue_meta: Optional[Mapping[str, dict]] = None,
    *,
    pulse_execution: bool = False,
) -> ActionLayerInput:
    A, B_accel = env.dynamics.discrete_matrices(spec.dt, spec.dt_integ)
    # Legacy episodes apply Δv/dt throughout the interval. The midterm
    # integration applies Δv at the decision epoch, then coasts under CW.
    B_dv = A[:, 3:6].copy() if pulse_execution else B_accel / spec.dt
    controlled: Dict[str, ActionCraftState] = {}
    models: Dict[str, Dict[str, np.ndarray]] = {}
    references: Dict[str, np.ndarray] = {}
    rules: Dict[str, np.ndarray] = {}
    reference_diagnostics: Dict[str, Dict[str, object]] = {}
    active_ids = sorted(
        craft_id for craft_id, craft in inp.attackers.items() if craft.alive
    )
    for craft_id in active_ids:
        craft = inp.attackers[craft_id]
        controlled[craft_id] = ActionCraftState(
            state=np.concatenate((craft.position, craft.velocity)),
            fuel=float(craft.fuel),
        )
        models[craft_id] = {"A": A.copy(), "B": B_dv.copy()}
        reference = _coerce_reference(craft_id, red_output, inp)
        rules[craft_id] = np.asarray(
            red_output.actions_dv.get(craft_id, np.zeros(3)), dtype=np.float64
        ).reshape(3)
        references[craft_id] = _reference_trajectory(reference, config.horizon, spec.dt)
        # Explicit policy-provided trajectories remain authoritative.  For the
        # standard behavior interface, preserve the physical consequence of
        # its current command instead of replacing braking with target chasing.
        # Opt-in stage_target_v1 keeps distant waypoints / closing velocity when
        # the historical pulse-then-coast seed would erase mission progress.
        ref_diag: Dict[str, object] = {
            "reference_source": (
                "planned_reference_trajectory"
                if reference.metadata.get("planned_reference_trajectory") is not None
                else "polynomial_reference"
            ),
            "strategy_phase": reference.metadata.get("strategy_phase")
            or reference.metadata.get("phase"),
            "stage_role": reference.metadata.get("stage_role"),
        }
        if (
            bool(reference.metadata.get("preserve_behavior_reference"))
            and reference.metadata.get("planned_reference_trajectory") is None
            and (
                env.execution_backend == "cw"
                or bool(config.twobody_linearize_with_cw)
            )
        ):
            mode = str(getattr(config, "reference_mode", "legacy_behavior_seed"))
            if mode == "stage_target_v1":
                references[craft_id], ref_diag = _stage_target_trajectory(
                    reference,
                    controlled[craft_id].state,
                    rules[craft_id],
                    A=A,
                    B=B_dv,
                    horizon=config.horizon,
                    dt=float(spec.dt),
                )
            else:
                references[craft_id] = _behavior_seed_trajectory(
                    controlled[craft_id].state,
                    rules[craft_id],
                    A=A,
                    B=B_dv,
                    horizon=config.horizon,
                )
                coast = _behavior_seed_trajectory(
                    controlled[craft_id].state,
                    np.zeros(3),
                    A=A,
                    B=B_dv,
                    horizon=config.horizon,
                )
                ref_diag = {
                    "reference_source": "legacy_behavior_seed_pulse_coast",
                    "strategy_phase": reference.metadata.get("strategy_phase")
                    or reference.metadata.get("phase"),
                    "stage_role": reference.metadata.get("stage_role"),
                    "waypoint_distance_m": float(
                        np.linalg.norm(
                            np.asarray(reference.position, dtype=np.float64).reshape(3)
                            - controlled[craft_id].state[:3]
                        )
                    ),
                    "coast_offset_at_h_m": float(
                        np.linalg.norm(
                            references[craft_id][config.horizon, :3]
                            - coast[config.horizon, :3]
                        )
                    ),
                }
        reference_diagnostics[craft_id] = ref_diag
    opponents = _predict_blue_defenders(
        inp,
        blue_dv,
        A=A,
        B=B_dv,
        horizon=config.horizon,
    )
    if env.execution_backend == "twobody":
        from ..dynamics.twobody import propagate_relative_twobody
        from dataclasses import replace as replace_physics
        physics = env.perturbation
        physics = replace_physics(physics,epoch_seconds=float(inp.time)+physics.epoch_seconds)
        opponents = {}
        for cid, craft in inp.defenders.items():
            if not craft.alive:continue
            commands=np.zeros((config.horizon,3))
            cap=min(spec.limits.max_impulse,max(0.,craft.fuel)) if craft.status=="active" else 0.
            command=np.asarray(blue_dv.get(cid,np.zeros(3)),dtype=float)
            commands[0]=command*min(1.,cap/max(float(np.linalg.norm(command)),1e-30))
            opponents[cid]=propagate_relative_twobody(np.r_[craft.position,craft.velocity],commands,
                dt=inp.dt,n_mean=env.mean_motion,perturbation=physics)[:,:3]
    if config.opponent_prediction == "known_rule":
        from .opponent_prediction import predict_rule_defenders
        opponents = predict_rule_defenders(inp, spec, blue_dv, rules,
            A=A, B=B_dv, horizon=config.horizon,dynamics_backend=env.execution_backend,
            n_mean=env.mean_motion,perturbation=env.perturbation)
    opponent_clearances={}
    if config.enable_rule_execution_safety and config.backend=='rule':
        # The environment freezes retired craft but the event evaluator still
        # measures their distances. They remain physical obstacles, not agents
        # whose controls we can optimize. Match that exact execution behavior.
        for cid,craft in inp.attackers.items():
            if not craft.alive:
                opponents[cid]=np.repeat(np.asarray(craft.position)[None,:],config.horizon+1,axis=0)
                opponent_clearances[cid]=float(spec.limits.safety_distance)
        for cid,craft in inp.defenders.items():
            if not craft.alive:
                opponents[cid]=np.repeat(np.asarray(craft.position)[None,:],config.horizon+1,axis=0)
    neighbours = {
        craft_id: tuple(other for other in active_ids if other != craft_id)
        for craft_id in active_ids
    }
    intent_parameters: Dict[str, Dict[str, object]] = {}
    decision_payoffs: Dict[str, float] = {}
    for craft_id in active_ids:
        meta = dict(red_output.meta.get(craft_id, {}) or {})
        ref = red_output.reference_states.get(craft_id)
        ref_meta = dict(getattr(ref, "metadata", {}) or {}) if ref is not None else {}
        cont = dict(meta.get("continuous_parameters") or ref_meta.get("continuous_parameters") or {})
        # Aim midcourse at the *assigned* live HVT — never the scenario primary
        # stub alone. Using inp.hvt after capturing blue_h1 leashed all reds to
        # the captured craft and opened range on the remaining target.
        assigned_id = (
            cont.get("target_id")
            or ref_meta.get("target_id")
            or red_output.assignments.get(craft_id)
            or (inp.hvt.craft_id if getattr(inp, "hvt", None) is not None else None)
        )
        hvts_live = inp.hvts if getattr(inp, "hvts", None) else {}
        aim_craft = None
        if assigned_id and assigned_id in hvts_live:
            cand = hvts_live[assigned_id]
            if getattr(cand, "alive", True):
                aim_craft = cand
        if aim_craft is None and hvts_live:
            alive = [c for c in hvts_live.values() if getattr(c, "alive", True)]
            if alive:
                aim_craft = sorted(alive, key=lambda c: c.craft_id)[0]
        if aim_craft is None and getattr(inp, "hvt", None) is not None:
            aim_craft = inp.hvt
        # Flatten decision continuous params into action-layer intent map.
        intent_parameters[craft_id] = {
            **{k: ref_meta[k] for k in ("behavior_strategy", "preserve_behavior_reference", "behavior_control_cap_mps", "fuel_reserve_mps") if k in ref_meta},
            **cont,
            "discrete_intent": meta.get("discrete_intent")
            or ref_meta.get("discrete_intent")
            or red_output.behavior_labels.get(craft_id, ""),
            "critical_state_score": float(
                meta.get("critical_state_score")
                or ref_meta.get("critical_state_score")
                or 0.0
            ),
            "ring_radius_m": cont.get("ring_radius_m", ref_meta.get("ring_radius_m")),
            "encircle_anchor_xyz": cont.get("encircle_anchor_xyz")
            or ref_meta.get("encircle_anchor_xyz"),
            "target_id": assigned_id,
            "phase": cont.get("phase", ref_meta.get("phase",ref_meta.get('strategy_phase'))),
            "sector_id": cont.get("sector_id", ref_meta.get("sector_id")),
            "hji_value": cont.get("hji_value", ref_meta.get("hji_value")),
            # Live assigned-HVT aim for midcourse CW (does not change capture_radius).
            "hvt_position": (
                np.asarray(aim_craft.position, dtype=np.float64).reshape(3).tolist()
                if aim_craft is not None
                else cont.get("hvt_position")
            ),
            "hvt_velocity": (
                np.asarray(aim_craft.velocity, dtype=np.float64).reshape(3).tolist()
                if aim_craft is not None
                else cont.get("hvt_velocity")
            ),
            "reference_mode": str(getattr(config, "reference_mode", "legacy_behavior_seed")),
            "objective_version": str(getattr(config, "objective_version", "legacy_v1")),
            "action_reference_diagnostics": dict(reference_diagnostics.get(craft_id) or {}),
            "stage_role": ref_meta.get("stage_role"),
            "target_motion_velocity": ref_meta.get("target_motion_velocity"),
            "desired_closing_velocity": ref_meta.get("desired_closing_velocity"),
            # Behavior relative closing rate (not ||desired_closing_velocity||).
            "desired_closing_speed_mps": ref_meta.get("desired_closing_speed_mps"),
        }
        # Canonical ring field only; drop legacy ring_radius if present in cont.
        if intent_parameters[craft_id].get("ring_radius_m") is None and "ring_radius" in cont:
            intent_parameters[craft_id]["ring_radius_m"] = float(cont["ring_radius"])
        intent_parameters[craft_id].pop("ring_radius", None)
        pay = dict(meta.get("payoff_terms") or ref_meta.get("payoff_terms") or {})
        # Prefer combined objective J when present; else sum finite scalars.
        if "J" in pay:
            decision_payoffs[craft_id] = float(pay["J"])
        else:
            decision_payoffs[craft_id] = float(
                sum(float(v) for v in pay.values() if np.isfinite(v))
            )

    # Auto-backend scores from live relative geometry (not time alone).
    pred_err = 0.0
    for craft_id in active_ids:
        craft = inp.attackers[craft_id]
        ref_traj = references[craft_id]
        pred_err = max(
            pred_err,
            float(np.linalg.norm(craft.position - ref_traj[0, :3]))
            / max(float(spec.limits.max_range), 1.0),
        )
    fuels = [float(inp.attackers[c].fuel) for c in active_ids]
    fuel_risk = float(np.mean([1.0 - min(1.0, f / max(spec.limits.max_impulse, 1e-6)) for f in fuels]))
    cov_score = float(np.clip(_blue_maneuver_score(inp) * 0.5 + pred_err * 0.5, 0.0, 1.0))
    # Task-layer graph if present on policy meta; else full red neighbourhood.
    contract = red_output.meta.get("_contract_layers", {}) or {}
    graph = contract.get("communication_graph") or {}
    if graph:
        neighbours = {
            craft_id: tuple(
                n for n in graph.get(craft_id, ()) if n in controlled
            )
            for craft_id in active_ids
        }

    blue_roles: Dict[str, str] = {}
    blue_targets: Dict[str, str] = {}
    blue_refs: Dict[str, np.ndarray] = {}
    blue_intents: Dict[str, str] = {}
    if bool(config.joint_nash_validation_mode):
        blue_meta = blue_meta or {}
        for craft in [*inp.defenders.values(), *(inp.hvts or {inp.hvt.craft_id: inp.hvt}).values()]:
            if not craft.alive:
                continue
            cid = craft.craft_id
            meta = blue_meta.get(cid, {})
            blue_roles[cid] = "hvt" if cid in (inp.hvts or {inp.hvt.craft_id: inp.hvt}) else "defender"
            blue_intents[cid] = str(meta.get("behavior", "protect_hvt_formation"))
            if blue_roles[cid] == "defender":
                target_id = meta.get("target_id")
                if target_id in inp.attackers:
                    blue_targets[cid] = str(target_id)
            elif spec.behavior is Behavior.PURSUIT_ESCAPE and active_ids:
                blue_targets[cid] = min(active_ids, key=lambda rid: float(np.linalg.norm(
                    inp.attackers[rid].position - craft.position)))
            position = np.asarray(meta.get("reference_position") if meta.get("reference_position") is not None
                                  else craft.position, dtype=float)
            velocity = np.asarray(meta.get("reference_velocity") if meta.get("reference_velocity") is not None
                                  else craft.velocity, dtype=float)
            blue_refs[cid] = np.asarray([
                np.r_[position + velocity * (k * spec.dt), velocity]
                for k in range(max(config.horizon, config.open_loop_horizon) + 1)
            ], dtype=float)

    return ActionLayerInput(
        epoch_time_s=float(inp.time)+float(getattr(env.perturbation,"epoch_seconds",0.)),
        controlled=controlled,
        linear_models=models,
        reference_trajectories=references,
        opponent_trajectories=opponents,
        comm_neighbors=neighbours,
        rule_actions=rules,
        assignments=dict(red_output.assignments),
        intents=dict(red_output.behavior_labels),
        intent_parameters=intent_parameters,
        decision_payoffs=decision_payoffs,
        dt=spec.dt,
        time_fraction=(float(inp.step) / max(float(spec.max_steps), 1.0)
                       if spec.max_steps is not None else 0.0),
        opponent_maneuver_score=_blue_maneuver_score(inp),
        prediction_error_score=float(np.clip(pred_err, 0.0, 1.0)),
        covariance_score=cov_score,
        nash_validation_mode=bool(getattr(config, "joint_nash_validation_mode", False)),
        blue_players=_blue_players_for_validation(inp, config),
        blue_reference_trajectories=blue_refs,
        blue_intents=blue_intents,
        blue_roles=blue_roles,
        blue_target_ids=blue_targets,
        joint_role_model=bool(config.joint_nash_validation_mode and spec.scenario_id.startswith("three_scene_")),
        capture_radius=(float(spec.limits.capture_radius) if config.joint_nash_validation_mode else 200.0),
        comm_connectivity_score=float(
            np.clip(
                np.mean([len(neighbours.get(c, ())) for c in active_ids])
                / max(len(active_ids) - 1, 1),
                0.0,
                1.0,
            )
        )
        if len(active_ids) > 1
        else 1.0,
        fuel_risk_score=float(np.clip(fuel_risk, 0.0, 1.0)),
        terminal_risk_score=float(
            np.clip(
                np.mean(
                    [
                        float(
                            np.linalg.norm(
                                inp.attackers[c].position - inp.hvt.position
                            )
                        )
                        / max(float(spec.limits.max_range), 1.0)
                        for c in active_ids
                    ]
                ),
                0.0,
                1.0,
            )
        ),
        max_impulse=spec.limits.max_impulse,
        max_range=spec.limits.max_range,
        opponent_clearances=opponent_clearances,
        # Planning margin must exceed one-step reachable separation under the
        # tiny impulse budget (max_impulse≪safety_distance/dt); otherwise ADMM
        # can creep under the physical same-team limit before the filter can recover.
        safety_distance=(spec.limits.safety_distance if config.enable_rule_execution_safety and config.backend=='rule'
                         else 1.28 * spec.limits.safety_distance),
        opponent_clearance=max(
            spec.limits.intercept_radius,
            0.0 if config.enable_rule_execution_safety and config.backend=='rule' else 0.75 * spec.limits.safety_distance,
        ),
    )


def _multisource_task_physics(task_options, config, *, mean_motion, dt):
    """Reject an explicitly different task model before allocating or stepping."""
    from ..task_layer.contract_benefit import _exact_key
    expected={"mean_motion":float(mean_motion),"dt":float(dt),"dynamics_backend":"twobody",
        "perturbation_model":"multisource","perturbation_j2_scale":float(config.j2_scale),
        "perturbation_j2_coefficient":float(config.j2_coefficient),
        "perturbation_earth_radius_m":float(config.earth_radius_m),
        "perturbation_drag_accel_mps2":float(config.drag_accel_mps2),
        "celestial_parameters":dict(config.celestial_parameters),"epoch_time_s":0.}
    merged=dict(task_options)
    for key,value in expected.items():
        if key in merged and _exact_key(merged[key]) != _exact_key(value):
            raise ValueError("task/execution multisource physics mismatch: "+key)
        merged[key]=value
    return merged


def run_red_offense_episode(
    scenario: ScenarioLike,
    *,
    seed: Optional[int] = None,
    red_policy: Optional[RedOffensePolicy] = None,
    control_backend: Optional[str] = None,
    action_config: Optional[ActionLayerConfig] = None,
    action_controller: Optional[ActionLayerController] = None,
    progress_callback=None,
    execution_mode: str = "business",
    observation_until_s: Optional[float] = None,
) -> EpisodeResult:
    """Run one episode; by default red uses the contract ``auto`` action layer."""

    spec = _coerce_scenario(scenario)
    if execution_mode not in ("business", "joint_validation"):
        raise ValueError("execution_mode must be business or joint_validation")
    if execution_mode == "joint_validation" and not spec.scenario_id.startswith("three_scene_"):
        raise ValueError("joint_validation is opt-in for the three specified scenes")
    if observation_until_s is not None and observation_until_s <= 0:
        raise ValueError("observation_until_s must be positive")
    run_seed = spec.seed if seed is None else int(seed)
    if action_config is None:
        config = ActionLayerConfig(backend=str(control_backend or "auto"))
    elif control_backend is not None:
        config = replace(action_config, backend=str(control_backend))
    else:
        config = action_config
    if execution_mode == "joint_validation":
        if config.backend not in ("open_loop", "admm_closed_loop"):
            raise ValueError("joint_validation requires open_loop or admm_closed_loop")
        config = replace(config, joint_nash_validation_mode=True,
            enable_exact_coupled_gne=True, enable_distributed_coupled_gne=True,
            coupled_gne_admm_formulation="state_control", enable_action_context_reset=True)
    config.validate()
    if config.perturbation_model == "multisource" and config.prediction_epoch_s != 0.:
        raise ValueError("episode starts at simulation t=0; prediction_epoch_s is set per planning call")
    controller = action_controller or ActionLayerController(config)

    # Execution must match the optimiser for an honest end-to-end claim.
    # twobody_linearize_with_cw keeps the optimiser on CW: execution stays CW
    # and the dynamics contract is labelled as mixed (not twobody end-to-end).
    pred = str(getattr(config, "dynamics_backend", "cw"))
    opt_is_twobody = pred == "twobody" and not bool(
        getattr(config, "twobody_linearize_with_cw", True)
    )
    execution_backend = "twobody" if opt_is_twobody else "cw"
    from ..action_layer.controller import _perturbation_config
    env = RedOffenseEnv(spec, execution_backend=execution_backend,
        perturbation=_perturbation_config(config) if opt_is_twobody else None)
    # Align the action-layer mean motion with the environment (same epoch n).
    if abs(float(getattr(config, "mean_motion", 0.0)) - float(env.mean_motion)) > 1.0e-9:
        config = replace(config, mean_motion=float(env.mean_motion))
        controller = action_controller or ActionLayerController(config)
    if config.perturbation_model == "multisource" and action_controller is not None:
        from ..task_layer.contract_benefit import _exact_key
        for key in ("dynamics_backend","twobody_linearize_with_cw","perturbation_model","mean_motion",
                    "j2_coefficient","earth_radius_m","j2_scale","drag_accel_mps2","celestial_parameters","prediction_epoch_s"):
            if _exact_key(getattr(controller.config,key)) != _exact_key(getattr(config,key)):
                raise ValueError("controller/execution multisource physics mismatch: "+key)
    if spec.enable_contract_layers:
        task_options = dict(spec.task_layer or {})
        task_options.setdefault("mean_motion", float(env.mean_motion))
        task_options.setdefault("dt", float(spec.dt))
        task_options.setdefault("dynamics_backend", execution_backend)
        task_options.setdefault("perturbation_model", str(config.perturbation_model) if opt_is_twobody else "none")
        task_options.setdefault("perturbation_j2_scale", float(config.j2_scale))
        task_options.setdefault("perturbation_j2_coefficient", float(config.j2_coefficient))
        task_options.setdefault("perturbation_earth_radius_m", float(config.earth_radius_m))
        task_options.setdefault("celestial_parameters",dict(config.celestial_parameters))
        task_options.setdefault("perturbation_drag_accel_mps2", float(config.drag_accel_mps2))
        if config.perturbation_model == "multisource":
            task_options=_multisource_task_physics(task_options,config,mean_motion=env.mean_motion,dt=spec.dt)
        spec = replace(spec, task_layer=task_options)
    policy = red_policy or create_red_policy(spec)
    if config.perturbation_model == "multisource" and getattr(policy,"task_manager",None) is not None:
        from dataclasses import asdict
        _multisource_task_physics(asdict(policy.task_manager.cfg),config,mean_motion=env.mean_motion,dt=spec.dt)
    if callable(getattr(policy, "reset", None)):
        policy.reset()
    from orbital_game.dynamics.execution_contract import describe_dynamics_contract

    dynamics_contract = describe_dynamics_contract(
        prediction_backend=pred,
        optimization_dynamics="twobody" if opt_is_twobody else "cw",
        execution_backend=execution_backend,
        control_prediction="impulse_dv",
        control_execution=(
            "impulse_dv" if execution_backend == "twobody" else "zoh_accel"
        ),
    )
    obs, _ = env.reset(seed=run_seed)
    decision_history: List[Dict[str, Any]] = []
    reference_trajectory: List[Dict[str, Any]] = []

    initial_ref = _reference_for_time(spec, 0.0)
    if initial_ref is not None:
        reference_trajectory.append({"step": 0, "time": 0.0, **initial_ref})

    done = False
    pending_failed: Tuple[str, ...] = ()
    pending_events: Tuple[dict, ...] = ()
    while not done and (observation_until_s is None or float(obs["time"]) < observation_until_s):
        hvt_reference = _reference_for_time(spec, float(obs["time"]))
        inp = parse_policy_input(
            obs,
            behavior=spec.behavior,
            dt=spec.dt,
            mean_motion=env.mean_motion,
            max_impulse=spec.limits.max_impulse,
            capture_radius=spec.limits.capture_radius,
            safety_distance=spec.limits.safety_distance,
            periodic_reference=hvt_reference,
            enable_contract_layers=bool(spec.enable_contract_layers),
            hvt_failed_ids=pending_failed,
            events_this_step=pending_events,
            execution_limits={"max_accel":spec.limits.max_accel,"max_range":spec.limits.max_range,"integration_step_s":spec.dt_integ,
                "planning_safety_distance":1.28*spec.limits.safety_distance,
                "opponent_clearance":max(spec.limits.intercept_radius,.75*spec.limits.safety_distance)},
            execution_backend=execution_backend,
        )
        blue_dv, blue_meta, computed_hvt_reference = compute_blue_opposition(inp, spec)
        inp = replace(
            inp,
            known_target_accelerations={
                cid: np.asarray(blue_dv[cid], dtype=np.float64).reshape(3) / spec.dt
                for cid in inp.hvts
                if cid in blue_dv
            },
        )
        use_known_rule_forecast = (
            (spec.strategy_parameters or {}).get("encircle_target_prediction") == "known_rule"
            or (bool(spec.enable_contract_layers) and spec.behavior == Behavior.PURSUIT_ESCAPE)
        )
        if use_known_rule_forecast and execution_mode == "business":
            if execution_backend!="cw":raise ValueError("known rule target prediction requires CW execution")
            from .opponent_prediction import predict_rule_blue_states
            forecast_A,forecast_B=env.dynamics.discrete_matrices(spec.dt,spec.dt_integ)
            forecast=predict_rule_blue_states(inp,spec,blue_dv,{},A=forecast_A,B=forecast_B/spec.dt,horizon=60)
            inp=replace(inp,predicted_blue_states=forecast,blue_prediction_model="known_rule_red_coast_no_future_events")
        red_output = policy.compute(inp)
        # Both calculations share the same analytic reference.  Keep the value
        # returned by the opponent policy to prove which reference drove H2.
        if computed_hvt_reference is not None:
            hvt_reference = computed_hvt_reference

        action_problem = _build_action_problem(
            inp,
            red_output,
            blue_dv,
            env,
            spec,
            config,
            blue_meta,
        )
        if execution_mode == "joint_validation":
            from .joint_validation import solve_joint_action
            from ..action_layer.types import ActionLayerResult
            try:
                action_result, blue_dv = solve_joint_action(action_problem, config, config.backend, blue_dv)
            except Exception as exc:
                fallback = ActionLayerController(replace(config, backend="rule", enable_rule_execution_safety=True))
                action_result = fallback.solve(action_problem, "rule")
                action_result.fallback_reason = f"joint_solver_failed: {type(exc).__name__}: {exc}"
                action_result.diagnostics.update({"joint_execution": False,
                    "joint_solver_error": action_result.fallback_reason,
                    "optimality_certificate_applies_to_executed": False})
        else:
            action_result = controller.solve(action_problem, config.backend)
        red_dv = action_result.actions_dv

        commanded_all = {
            **{key: np.asarray(value, dtype=np.float64).reshape(3) for key, value in red_dv.items()},
            **{key: np.asarray(value, dtype=np.float64).reshape(3) for key, value in blue_dv.items()},
        }
        if execution_backend == "twobody":
            # Impulsive Δv + two-body coast — same semantics as the planner.
            impulses = {
                craft_id: np.asarray(command, dtype=np.float64).reshape(3).copy()
                for craft_id, command in commanded_all.items()
            }
            # Optional process disturbance as an additive Δv (not ZOH accel).
            tl = getattr(spec, "task_layer", None) or {}
            proc_seq = tl.get("process_accel_sequence_mps2")
            proc_sigma = float(tl.get("process_accel_sigma_mps2") or 0.0)
            if proc_seq or proc_sigma > 0.0:
                step_i = int(obs.get("step", 0))
                if isinstance(proc_seq, list) and step_i < len(proc_seq):
                    noise_a = np.asarray(proc_seq[step_i], dtype=np.float64).reshape(3)
                else:
                    rng_p = np.random.default_rng(int(spec.seed) * 100003 + step_i)
                    noise_a = rng_p.normal(0.0, max(proc_sigma, 0.0), size=3)
                noise_dv = noise_a * float(spec.dt)
                for craft_id in list(impulses.keys()):
                    impulses[craft_id] = impulses[craft_id] + noise_dv
            next_obs, done, info = env.step_impulses(impulses)
        else:
            accelerations = {
                craft_id: delta_v_to_acceleration(command, spec.dt, spec.limits.max_accel)
                for craft_id, command in commanded_all.items()
            }
            # Bounded process disturbance from seed realization (task_layer), if any.
            tl = getattr(spec, "task_layer", None) or {}
            proc_seq = tl.get("process_accel_sequence_mps2")
            proc_sigma = float(tl.get("process_accel_sigma_mps2") or 0.0)
            if proc_seq or proc_sigma > 0.0:
                step_i = int(obs.get("step", 0))
                if isinstance(proc_seq, list) and step_i < len(proc_seq):
                    noise = np.asarray(proc_seq[step_i], dtype=np.float64).reshape(3)
                else:
                    rng_p = np.random.default_rng(int(spec.seed) * 100003 + step_i)
                    noise = rng_p.normal(0.0, max(proc_sigma, 0.0), size=3)
                for craft_id in list(accelerations.keys()):
                    accelerations[craft_id] = (
                        np.asarray(accelerations[craft_id], dtype=np.float64) + noise
                    )
            next_obs, done, info = env.step(accelerations)
        pending_failed = tuple(str(item) for item in info.get("hvt_failed_ids", ()))
        pending_events = tuple(dict(item) for item in info.get("events_this_step", ()))
        applied_all = {
            craft_id: np.asarray(value, dtype=np.float64).copy()
            for craft_id, value in info["applied_acceleration"].items()
        }
        if execution_mode == "joint_validation":
            mismatch = max((float(np.linalg.norm(applied_all[cid] * spec.dt - command))
                            for cid, command in commanded_all.items()), default=0.0)
            action_result.diagnostics["environment_command_mismatch_mps"] = mismatch
            if mismatch > 1e-8:
                action_result.diagnostics["optimality_certificate_applies_to_executed"] = False
        red_applied = {
            craft_id: applied_all[craft_id]
            for craft_id in red_dv
            if craft_id in applied_all
        }
        contract_meta = red_output.meta.get("_contract_layers", {})
        decision_history.append(
            {
                "step": int(obs["step"]),
                "time": float(obs["time"]),
                "result_step": int(info["step"]),
                "result_time": float(info["time"]),
                "assignments": dict(red_output.assignments),
                "actions_dv": {
                    key: np.asarray(value, dtype=np.float64).copy()
                    for key, value in red_dv.items()
                },
                "rule_actions_dv": {
                    key: np.asarray(value, dtype=np.float64).copy()
                    for key, value in red_output.actions_dv.items()
                },
                # Full-team alias used by limit acceptance and trace export.
                "commanded_delta_v": {
                    key: value.copy() for key, value in commanded_all.items()
                },
                "applied_acceleration": {
                    key: value.copy() for key, value in applied_all.items()
                },
                "red_applied_acceleration": red_applied,
                "behavior_labels": dict(red_output.behavior_labels),
                "reference_states": {
                    key: {
                        "target_id": value.target_id,
                        "intent": value.intent,
                        "position": value.position.copy(),
                        "velocity": value.velocity.copy(),
                        "acceleration": value.acceleration.copy(),
                        "phase": value.phase,
                        "metadata": dict(value.metadata),
                    }
                    for key, value in red_output.reference_states.items()
                },
                "control_backend_requested": action_result.requested_backend,
                "execution_mode": execution_mode,
                "control_backend_resolved": action_result.resolved_backend,
                "action_layer_diagnostics": dict(action_result.diagnostics),
                "opponent_prediction_model": config.opponent_prediction,
                "predicted_opponent_positions": {
                    key: np.asarray(value).copy()
                    for key, value in action_problem.opponent_trajectories.items()
                },
                "action_layer_fallback_reason": action_result.fallback_reason,
                "planned_states": {
                    key: np.asarray(value, dtype=np.float64).copy()
                    for key, value in action_result.planned_states.items()
                },
                "planned_controls": {
                    key: np.asarray(value, dtype=np.float64).copy()
                    for key, value in action_result.planned_controls.items()
                },
                "red_meta": {
                    key: value
                    for key, value in red_output.meta.items()
                    if key != "_contract_layers"
                },
                "contract_layers": dict(contract_meta) if contract_meta else {},
                "blue_meta": blue_meta,
                "hvt_reference": hvt_reference,
                "events": list(info["events_this_step"]),
                "hvt_failed_ids": list(info.get("hvt_failed_ids", [])),
                "captured_hvts": list(info.get("captured_hvts", [])),
            }
        )
        if progress_callback is not None:
            progress_callback(decision_history[-1])
        obs = next_obs
        final_ref = _reference_for_time(spec, float(obs["time"]))
        if final_ref is not None:
            reference_trajectory.append(
                {"step": int(obs["step"]), "time": float(obs["time"]), **final_ref}
            )

    history = env.get_history()
    events = env.get_all_events()
    outcome = env.outcome or "observation_window_unverified"
    metrics = _compute_metrics(
        spec,
        history,
        decision_history,
        outcome=outcome,
        duration_s=env.time,
        policy=policy,
        captured_hvts=list(env.captured_hvts),
        failed_hvts=list(env.failed_hvts),
    )
    metrics["dynamics_contract"] = dict(dynamics_contract)
    metrics["execution_backend"] = execution_backend
    metrics["execution_mode"] = execution_mode
    metrics["observation_until_s"] = observation_until_s
    metrics["execution_perturbation"] = str(config.perturbation_model) if opt_is_twobody else "none"
    if config.perturbation_model == "multisource":
        metrics["multisource_physics"] = {"parameters":dict(config.celestial_parameters),
            "j2":config.j2_coefficient,"j2_scale":config.j2_scale,"earth_radius_m":config.earth_radius_m,
            "reference":"kinematic circular equatorial chief", "clock":"simulation seconds from ephemeris time_origin",
            "forces":["J2","geocentric_sun_gravity","geocentric_moon_gravity","cannonball_SRP_with_eclipse"]}
    metrics["task_layer_physics"] = {k:(spec.task_layer or {}).get(k) for k in ("dynamics_backend","mean_motion","perturbation_model","utility_model")} if spec.enable_contract_layers else None
    metrics["behavior_strategy"] = spec.behavior_strategy
    metrics["strategy_parameters"] = dict(spec.strategy_parameters or {})
    metrics["mean_motion"] = float(env.mean_motion)
    return EpisodeResult(
        scenario_id=spec.scenario_id,
        behavior=spec.behavior.value,
        seed=run_seed,
        outcome=outcome,
        steps=env.step_count,
        duration_s=env.time,
        metrics=metrics,
        history=history,
        events=events,
        decision_history=decision_history,
        reference_trajectory=reference_trajectory,
    )


def run_scenario_matrix(
    scenarios: Iterable[ScenarioLike],
    *,
    seed: Optional[int] = None,
    control_backend: Optional[str] = None,
    action_config: Optional[ActionLayerConfig] = None,
) -> List[EpisodeResult]:
    """Run the project test scenarios (or any iterable) in caller order."""

    return [
        run_red_offense_episode(
            scenario,
            seed=seed,
            control_backend=control_backend,
            action_config=action_config,
        )
        for scenario in scenarios
    ]


def _compute_metrics(
    spec: ScenarioSpec,
    history: List[Dict[str, Any]],
    decisions: List[Dict[str, Any]],
    *,
    outcome: str,
    duration_s: float,
    policy: Any = None,
    captured_hvts: Optional[List[str]] = None,
    failed_hvts: Optional[List[str]] = None,
) -> Dict[str, Any]:
    hvt_ids = [craft.craft_id for craft in (spec.hvts or (spec.hvt,))]
    hvt_id = hvt_ids[0]
    for snapshot in history:
        for cid, craft in snapshot["spacecraft"].items():
            if craft.get("is_hvt") and cid not in hvt_ids:
                hvt_ids.append(cid)
    attacker_ids = [craft.craft_id for craft in spec.attackers]
    defender_ids = [craft.craft_id for craft in spec.defenders]
    min_hvt_distances: List[float] = []
    hvt_positions: List[np.ndarray] = []
    same_team_min = float("inf")
    closest_red_blue_defender = float("inf")
    safety_violations = 0
    safety_violation_events: List[Dict[str, Any]] = []
    finite_states = True

    for snap_i, snapshot in enumerate(history):
        spacecraft = snapshot["spacecraft"]
        step_i = int(snapshot.get("step", snap_i))
        alive_hvt_ids = [
            hid
            for hid in hvt_ids
            if hid in spacecraft and spacecraft[hid]["status"] in ("active", "fuel_depleted")
        ] or [hid for hid in hvt_ids if hid in spacecraft]
        per_attacker_min = []
        for craft_id in attacker_ids:
            attacker_pos = np.asarray(spacecraft[craft_id]["pos"], dtype=np.float64)
            per_attacker_min.append(
                min(
                    float(np.linalg.norm(attacker_pos - np.asarray(spacecraft[hid]["pos"], dtype=np.float64)))
                    for hid in alive_hvt_ids
                )
            )
        min_hvt_distances.append(min(per_attacker_min))
        hvt_positions.append(np.asarray(spacecraft[hvt_id]["pos"], dtype=np.float64))
        for attacker_id in attacker_ids:
            for defender_id in defender_ids:
                closest_red_blue_defender = min(
                    closest_red_blue_defender,
                    float(
                        np.linalg.norm(
                            np.asarray(spacecraft[attacker_id]["pos"], dtype=np.float64)
                            - np.asarray(spacecraft[defender_id]["pos"], dtype=np.float64)
                        )
                    ),
                )

        def _role(cid: str) -> str:
            if cid in attacker_ids:
                return "red"
            if cid in hvt_ids:
                return "hvt"
            return "blue"

        # Same-team pairs (red-red, blue-blue including HVT).
        for team_ids, pair_kind in (
            (attacker_ids, "red_red"),
            ([*defender_ids, *hvt_ids], "blue_blue"),
        ):
            team_ids = [cid for cid in team_ids if cid in spacecraft]
            for left_index, left_id in enumerate(team_ids):
                for right_id in team_ids[left_index + 1 :]:
                    distance = float(
                        np.linalg.norm(
                            np.asarray(spacecraft[left_id]["pos"], dtype=np.float64)
                            - np.asarray(spacecraft[right_id]["pos"], dtype=np.float64)
                        )
                    )
                    same_team_min = min(same_team_min, distance)
                    if distance < spec.limits.safety_distance:
                        safety_violations += 1
                        ctrl = {}
                        if snap_i < len(decisions):
                            ctrl = dict(decisions[snap_i].get("commanded_delta_v") or {})
                        safety_violation_events.append(
                            {
                                "step": step_i,
                                "pair": f"{left_id}|{right_id}",
                                "pair_kind": pair_kind,
                                "role_a": _role(left_id),
                                "role_b": _role(right_id),
                                "distance_m": distance,
                                "required_distance_m": float(spec.limits.safety_distance),
                                "control_a": list(np.asarray(ctrl.get(left_id, [0, 0, 0]), dtype=float).reshape(3)),
                                "control_b": list(np.asarray(ctrl.get(right_id, [0, 0, 0]), dtype=float).reshape(3)),
                            }
                        )
        # Cross-team red-blue pairs.
        # Same-team safety_distance is NOT the red–blue combat threshold:
        # defender contact uses intercept_radius (hard collision-scale clearance).
        # Approaches into capture_radius of an HVT are legitimate capture attempts.
        red_blue_clearance = float(getattr(spec.limits, "intercept_radius", spec.limits.safety_distance))
        for left_id in attacker_ids:
            for right_id in defender_ids:
                distance = float(
                    np.linalg.norm(
                        np.asarray(spacecraft[left_id]["pos"], dtype=np.float64)
                        - np.asarray(spacecraft[right_id]["pos"], dtype=np.float64)
                    )
                )
                if distance < red_blue_clearance:
                    safety_violations += 1
                    ctrl = {}
                    if snap_i < len(decisions):
                        ctrl = dict(decisions[snap_i].get("commanded_delta_v") or {})
                    safety_violation_events.append(
                        {
                            "step": step_i,
                            "pair": f"{left_id}|{right_id}",
                            "pair_kind": "red_blue",
                            "role_a": "red",
                            "role_b": "blue",
                            "distance_m": distance,
                            "required_distance_m": red_blue_clearance,
                            "control_a": list(np.asarray(ctrl.get(left_id, [0, 0, 0]), dtype=float).reshape(3)),
                            "control_b": list(np.asarray(ctrl.get(right_id, [0, 0, 0]), dtype=float).reshape(3)),
                        }
                    )
        for craft in spacecraft.values():
            finite_states = finite_states and bool(
                np.all(np.isfinite(np.asarray(craft["pos"], dtype=np.float64)))
                and np.all(np.isfinite(np.asarray(craft["vel"], dtype=np.float64)))
                and np.isfinite(float(craft["fuel"]))
            )

    initial_distance = float(min_hvt_distances[0])
    minimum_distance = float(min(min_hvt_distances))
    final_distance = float(min_hvt_distances[-1])
    closure_fraction = (initial_distance - minimum_distance) / max(initial_distance, 1e-12)
    closure_rate = (initial_distance - final_distance) / max(duration_s, 1e-12)
    z_values = np.asarray([position[2] for position in hvt_positions], dtype=np.float64)
    z_peak_to_peak = float(np.max(z_values) - np.min(z_values))

    period_closure_error: Optional[float] = None
    if spec.periodic_reference is not None and duration_s + 1e-9 >= spec.periodic_reference.period:
        target_time = spec.periodic_reference.period
        snapshot_index = min(
            range(len(history)),
            key=lambda idx: abs(float(history[idx]["time"]) - target_time),
        )
        if abs(float(history[snapshot_index]["time"]) - target_time) <= 0.5 * spec.dt + 1e-9:
            period_closure_error = float(
                np.linalg.norm(hvt_positions[snapshot_index] - hvt_positions[0])
            )

    max_commanded_dv = 0.0
    max_applied_accel = 0.0
    finite_commands = True
    for decision in decisions:
        for command in decision["commanded_delta_v"].values():
            vector = np.asarray(command, dtype=np.float64)
            finite_commands = finite_commands and bool(vector.shape == (3,) and np.all(np.isfinite(vector)))
            max_commanded_dv = max(max_commanded_dv, float(np.linalg.norm(vector)))
        for acceleration in decision["applied_acceleration"].values():
            vector = np.asarray(acceleration, dtype=np.float64)
            finite_commands = finite_commands and bool(vector.shape == (3,) and np.all(np.isfinite(vector)))
            max_applied_accel = max(max_applied_accel, float(np.linalg.norm(vector)))

    final_spacecraft = history[-1]["spacecraft"]
    all_crafts = (*spec.attackers, *spec.defenders, *(spec.hvts or (spec.hvt,)))
    fuel_used = {
        craft.craft_id: float(craft.fuel - float(final_spacecraft[craft.craft_id]["fuel"]))
        for craft in all_crafts
    }
    for cid in hvt_ids:
        if cid not in fuel_used:
            first = next(s["spacecraft"][cid] for s in history if cid in s["spacecraft"])
            fuel_used[cid] = float(first["fuel"])-float(final_spacecraft[cid]["fuel"])
    red_attackers_surviving = sum(
        final_spacecraft[craft_id]["status"] in ("active", "fuel_depleted")
        for craft_id in attacker_ids
    )
    red_attackers_intercepted = sum(
        final_spacecraft[craft_id]["status"] == "intercepted"
        for craft_id in attacker_ids
    )
    red_attacker_total_fuel_used = sum(fuel_used[craft_id] for craft_id in attacker_ids)
    blue_defender_total_fuel_used = sum(fuel_used[craft_id] for craft_id in defender_ids)
    hvt_fuel_used = sum(fuel_used[craft_id] for craft_id in hvt_ids)

    resolved_backends = [
        str(decision.get("control_backend_resolved", "rule")) for decision in decisions
    ]
    backend_counts = {
        backend: resolved_backends.count(backend)
        for backend in ("rule", "open_loop", "admm_closed_loop")
    }
    backend_switch_count = sum(
        left != right for left, right in zip(resolved_backends, resolved_backends[1:])
    )
    fallback_count = sum(
        bool(decision.get("action_layer_fallback_reason")) for decision in decisions
    )
    solver_times = np.asarray(
        [
            float(decision.get("action_layer_diagnostics", {}).get("solve_time_s", 0.0))
            for decision in decisions
        ],
        dtype=np.float64,
    )
    admm_diagnostics = [
        decision.get("action_layer_diagnostics", {})
        for decision in decisions
        if decision.get("control_backend_resolved") == "admm_closed_loop"
    ]
    admm_converged_count = sum(bool(diag.get("converged")) for diag in admm_diagnostics)
    admm_primal = [
        float(diag["primal_residual"])
        for diag in admm_diagnostics
        if diag.get("primal_residual") is not None
    ]
    admm_dual = [
        float(diag["dual_residual"])
        for diag in admm_diagnostics
        if diag.get("dual_residual") is not None
    ]
    open_loop_kkt = [
        float(decision.get("action_layer_diagnostics", {}).get("kkt_residual", 0.0))
        for decision in decisions
        if decision.get("control_backend_resolved") == "open_loop"
    ]

    encirclement_formed = False
    encirclement_min_max_gap = None
    encirclement_best_radial_error = None
    encirclement_radial_metric_status = "n/a"
    if spec.behavior is Behavior.ENCIRCLEMENT:
        encirclement_radial_metric_status = "ok"
        gap_values: List[float] = []
        radial_error_values: List[float] = []
        radial_missing = False
        for decision_index, decision in enumerate(decisions):
            snapshot = history[min(decision_index + 1, len(history) - 1)]["spacecraft"]
            active_ids = [
                craft_id
                for craft_id in attacker_ids
                if snapshot[craft_id]["status"] in ("active", "fuel_depleted")
            ]
            # Angle gap is pure geometry: any ≥3 surviving red craft.
            if len(active_ids) < 3:
                continue
            hvt_position = np.asarray(snapshot[hvt_id]["pos"], dtype=np.float64)
            offsets = [
                np.asarray(snapshot[craft_id]["pos"], dtype=np.float64) - hvt_position
                for craft_id in active_ids
            ]
            angles = np.sort(
                np.mod(
                    np.asarray([np.arctan2(offset[1], offset[0]) for offset in offsets]),
                    2.0 * np.pi,
                )
            )
            gaps = np.diff(np.concatenate((angles, [angles[0] + 2.0 * np.pi])))
            max_gap_deg = float(np.degrees(np.max(gaps)))
            gap_values.append(max_gap_deg)

            radii = []
            for craft_id in active_ids:
                reference = decision.get("reference_states", {}).get(craft_id, {})
                meta = dict(reference.get("metadata") or {})
                intent_p = dict((decision.get("intent_parameters") or {}).get(craft_id) or {})
                radius = meta.get("ring_radius_m")
                if radius is None:
                    radius = intent_p.get("ring_radius_m")
                if radius is None:
                    # Legacy alias only as fallback; canonical field is ring_radius_m.
                    radius = meta.get("ring_radius") or intent_p.get("ring_radius")
                if radius is not None:
                    radii.append(float(radius))
            if len(radii) != len(active_ids):
                radial_missing = True
                relative_error = None
            else:
                relative_error = max(
                    abs(float(np.linalg.norm(offset)) - radius) / max(radius, 1.0e-9)
                    for offset, radius in zip(offsets, radii)
                )
                radial_error_values.append(float(relative_error))
            if relative_error is not None and max_gap_deg <= 160.0 and relative_error <= 0.25:
                encirclement_formed = True
                # Same-frame geometry for the success event (do not mix bests later).
                encirclement_min_max_gap = float(max_gap_deg)
                encirclement_best_radial_error = float(relative_error)
        # If never formed, keep diagnostic mins for analysis only — gates must
        # use encirclement_formed / same-frame fields, not these alone.
        if not encirclement_formed:
            if gap_values:
                encirclement_min_max_gap = float(min(gap_values))
            if radial_error_values:
                encirclement_best_radial_error = float(min(radial_error_values))
            elif radial_missing:
                encirclement_radial_metric_status = "metric_input_missing"
                encirclement_best_radial_error = None
        elif radial_missing and encirclement_best_radial_error is None:
            encirclement_radial_metric_status = "metric_input_missing"

    assignment_trace = [dict(decision.get("assignments", {})) for decision in decisions]
    auction_rounds = [
        int(decision.get("contract_layers", {}).get("auction_rounds", 0)) for decision in decisions
    ]
    consensus_rounds = [
        int(decision.get("contract_layers", {}).get("consensus_rounds", 0)) for decision in decisions
    ]
    demand_mismatch = {}
    for decision in decisions:
        demand_mismatch = dict(decision.get("contract_layers", {}).get("demand_mismatch", {})) or demand_mismatch
    intent_switches = 0
    if isinstance(policy, ContractLayersRedPolicy):
        intent_switches = int(policy.intent_switch_count)
        auction_round_total = int(policy.auction_round_total)
        consensus_round_total = int(policy.consensus_round_total)
    else:
        auction_round_total = int(sum(auction_rounds))
        consensus_round_total = int(sum(consensus_rounds))
        prev_labels = None
        for decision in decisions:
            labels = dict(decision.get("behavior_labels", {}))
            if prev_labels is not None:
                intent_switches += sum(
                    prev_labels.get(aid) != labels.get(aid) for aid in labels
                )
            prev_labels = labels

    captured = list(captured_hvts or [])
    failed = list(failed_hvts or [])
    if not captured:
        captured = [
            hid for hid in hvt_ids if final_spacecraft[hid]["status"] == "captured"
        ]
    from .capture_metrics import capture_metrics
    mission_capture = capture_metrics(final_spacecraft)
    return {
        "scenario_id": spec.scenario_id,
        "behavior": spec.behavior.value,
        "scale": spec.scale_label,
        "outcome": outcome,
        "steps": len(decisions),
        "duration_s": float(duration_s),
        "initial_hvt_distance_m": initial_distance,
        "initial_min_hvt_distance_m": initial_distance,
        "minimum_hvt_distance_m": minimum_distance,
        "min_hvt_distance_m": minimum_distance,
        "final_hvt_distance_m": final_distance,
        "final_min_hvt_distance_m": final_distance,
        "closure_fraction": float(closure_fraction),
        "closure_rate_mps": float(closure_rate),
        "hvt_survival_time_s": float(duration_s),
        "hvt_z_peak_to_peak_m": z_peak_to_peak,
        "period_closure_error_m": period_closure_error,
        "red_attackers_surviving": int(red_attackers_surviving),
        "red_attackers_intercepted": int(red_attackers_intercepted),
        "hvt_captured": bool(any(final_spacecraft[hid]["status"] == "captured" for hid in hvt_ids)),
        "captured_hvts": captured,
        "failed_hvts": failed,
        **mission_capture,
        "assignment": assignment_trace[-1] if assignment_trace else {},
        "assignment_trace": assignment_trace,
        "auction_rounds": int(sum(auction_rounds)),
        "auction_round_total": int(auction_round_total),
        "intent_switches": int(intent_switches),
        "consensus_rounds": int(consensus_round_total),
        "demand_mismatch": demand_mismatch,
        "enable_contract_layers": bool(spec.enable_contract_layers),
        "closest_red_blue_defender_distance_m": (
            None
            if not np.isfinite(closest_red_blue_defender)
            else float(closest_red_blue_defender)
        ),
        "red_attacker_total_fuel_used_mps": float(red_attacker_total_fuel_used),
        "blue_defender_total_fuel_used_mps": float(blue_defender_total_fuel_used),
        "hvt_fuel_used_mps": float(hvt_fuel_used),
        "control_backend_requested": (
            str(decisions[0].get("control_backend_requested", "rule"))
            if decisions
            else "rule"
        ),
        "control_backend_counts": backend_counts,
        "backend_switch_count": int(backend_switch_count),
        "fallback_count": int(fallback_count),
        "solver_time_mean_s": float(np.mean(solver_times)) if len(solver_times) else 0.0,
        "solver_time_p95_s": float(np.percentile(solver_times, 95)) if len(solver_times) else 0.0,
        "solver_time_max_s": float(np.max(solver_times)) if len(solver_times) else 0.0,
        "admm_calls": len(admm_diagnostics),
        "admm_converged_calls": int(admm_converged_count),
        "admm_convergence_rate": (
            float(admm_converged_count / len(admm_diagnostics))
            if admm_diagnostics
            else None
        ),
        "admm_final_primal_residual_mean": (
            float(np.mean(admm_primal)) if admm_primal else None
        ),
        "admm_final_dual_residual_mean": (
            float(np.mean(admm_dual)) if admm_dual else None
        ),
        "open_loop_kkt_residual_mean": (
            float(np.mean(open_loop_kkt)) if open_loop_kkt else None
        ),
        "encirclement_formed": bool(encirclement_formed),
        "encirclement_same_frame_success": bool(encirclement_formed),
        "encirclement_min_max_gap_deg": encirclement_min_max_gap,
        "encirclement_best_radial_error_fraction": encirclement_best_radial_error,
        "encirclement_radial_metric_status": encirclement_radial_metric_status,
        "minimum_same_team_distance_m": (
            None if not np.isfinite(same_team_min) else float(same_team_min)
        ),
        "safety_violations": int(safety_violations),
        "safety_violation_events": list(safety_violation_events),
        "finite_3d_states": bool(finite_states),
        "finite_3d_commands": bool(finite_commands),
        "max_commanded_delta_v_mps": float(max_commanded_dv),
        "max_applied_acceleration_mps2": float(max_applied_accel),
        "delta_v_within_limit": bool(max_commanded_dv <= spec.limits.max_impulse + 1e-9),
        "acceleration_within_limit": bool(max_applied_accel <= spec.limits.max_accel + 1e-9),
        "fuel_used_mps": fuel_used,
    }
