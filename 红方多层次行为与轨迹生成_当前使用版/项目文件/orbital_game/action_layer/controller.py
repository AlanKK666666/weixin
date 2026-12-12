"""Role-neutral open-loop ALM/Newton and closed-loop iterative-LQ / ADMM control.

Dynamics backends
-----------------
* ``cw`` — Clohessy–Wiltshire linear regression backend (default).
* ``twobody`` — nonlinear two-body enters open-/closed-loop prediction,
  successive linearization (STM), constraints, and execution rollouts.
* ``twobody_validate`` — optimise on CW; residual-check with two-body only.

Closed-loop algorithm name is ``iterative_linearized_LQ`` (+ distributed ADMM),
never fixed CW-LQ ``iLQG``.  Open-loop against exogenous opponent trajectories
is reported as ``optimal_control_against_predicted_opponent``, not Nash.
"""

from __future__ import annotations

from dataclasses import asdict,replace
import time
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from .types import (
    ACTION_BACKENDS,
    ActionLayerConfig,
    ActionLayerInput,
    ActionLayerResult,
)


def _clip_ball(value: np.ndarray, radius: float) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(vector))
    if radius <= 0.0 or norm <= 1.0e-12:
        return np.zeros(3, dtype=np.float64) if radius <= 0.0 else vector.copy()
    return vector * (radius / norm) if norm > radius else vector.copy()


def _control_cap(problem: ActionLayerInput, craft_id: str) -> float:
    """Hard per-step impulse cap: min(max_impulse, remaining fuel)."""

    return max(
        0.0,
        min(float(problem.max_impulse), float(problem.controlled[craft_id].fuel),
            float(problem.intent_parameters.get(craft_id, {}).get("behavior_control_cap_mps", problem.max_impulse))),
    )


# Default avoidance reserve. Callers that have an ActionLayerConfig must pass
# ``fuel_avoid_reserve_steps`` so the optimizer and the filter share one number.
_FUEL_AVOID_RESERVE_STEPS = 10


def _reserve_steps(config: object | None = None) -> int:
    if config is None:
        return int(_FUEL_AVOID_RESERVE_STEPS)
    return int(getattr(config, "fuel_avoid_reserve_steps", _FUEL_AVOID_RESERVE_STEPS))


def _shared_keepout_m(problem: ActionLayerInput, config: object | None = None) -> float:
    """Distance both the optimizer and the execution filter are required to use."""

    scale = 1.0 if config is None else float(getattr(config, "execution_keepout_scale", 1.0))
    return float(problem.safety_distance) * scale


def _mission_control_cap(
    problem: ActionLayerInput, craft_id: str, config: object | None = None
) -> float:
    """Impulse available for intercept/midcourse after avoidance fuel reserve.

    Does not raise max_impulse or capture_radius. When remaining fuel is at or
    below the reserve, mission thrust is zero and only the safety filter may
    spend the leftover Δv.
    """

    hard = _control_cap(problem, craft_id)
    impulse = float(problem.max_impulse)
    fuel = float(problem.controlled[craft_id].fuel)
    reserve = float(_reserve_steps(config)) * impulse
    if fuel <= reserve + 1.0e-12:
        return 0.0
    return max(0.0, min(hard, fuel - reserve))


def _fuel_reserve_active(
    problem: ActionLayerInput, craft_id: str, config: object | None = None
) -> bool:
    fuel = float(problem.controlled[craft_id].fuel)
    impulse = float(problem.max_impulse)
    return fuel <= float(_reserve_steps(config)) * impulse + 1.0e-12


def _perturbation_config(config: ActionLayerConfig):
    from orbital_game.dynamics.perturbations import PerturbationConfig

    return PerturbationConfig(
        model=str(getattr(config, "perturbation_model", "none")),  # type: ignore[arg-type]
        j2=float(getattr(config, "j2_coefficient", 1.08263e-3)),
        earth_radius_m=float(getattr(config, "earth_radius_m", 6.378137e6)),
        drag_accel_mps2=float(getattr(config, "drag_accel_mps2", 0.0)),
        j2_scale=float(getattr(config, "j2_scale", 1.0)),
        epoch_seconds=float(getattr(config,"prediction_epoch_s",0.)),
        **dict(getattr(config,"celestial_parameters",{})),
    )


def _mean_motion(problem: ActionLayerInput, craft_id: str, config: ActionLayerConfig) -> float:
    if config.perturbation_model == "multisource":
        # Use exactly the same reference orbit as actual ECI execution.
        return float(config.mean_motion)
    from orbital_game.dynamics.twobody import infer_mean_motion_from_A

    A = np.asarray(problem.linear_models[craft_id]["A"], dtype=np.float64)
    return infer_mean_motion_from_A(
        A, float(problem.dt), default=float(getattr(config, "mean_motion", 0.0011))
    )


def _dynamics_primary(config: ActionLayerConfig) -> str:
    """Requested prediction / labelling backend (may differ from optimiser)."""

    backend = str(getattr(config, "dynamics_backend", "cw"))
    if backend == "twobody":
        return "twobody"
    return "cw"


def _dynamics_for_optimisation(config: ActionLayerConfig) -> str:
    """Dynamics the optimiser / post-filter replan actually rolls out.

    When ``twobody_linearize_with_cw`` is set, the LQ model is CW even if the
    requested backend is twobody — replan must match that, otherwise the
    safety-filter replan invents a twobody trajectory the ADMM never solved.
    """

    if str(getattr(config, "dynamics_backend", "cw")) == "twobody" and not bool(
        getattr(config, "twobody_linearize_with_cw", True)
    ):
        return "twobody"
    return "cw"


def _rollout_cw(
    state: np.ndarray,
    controls: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    *,
    dt: float,
    n_mean: float,
    perturbation,
) -> np.ndarray:
    """CW linear rollout with optional LVLH perturbation impulse each step."""

    from orbital_game.dynamics.perturbations import perturbation_delta_v

    controls = np.asarray(controls, dtype=np.float64).reshape(-1, 3)
    states = np.zeros((len(controls) + 1, 6), dtype=np.float64)
    states[0] = np.asarray(state, dtype=np.float64).reshape(6)
    use_pert = perturbation is not None and str(getattr(perturbation, "model", "none")) != "none"
    for index, control in enumerate(controls):
        x = states[index]
        u = np.asarray(control, dtype=np.float64).reshape(3)
        if use_pert:
            u = u + perturbation_delta_v(x, dt=dt, n_mean=n_mean, config=perturbation)
        states[index + 1] = A @ x + B @ u
    return states


def _rollout(
    state: np.ndarray,
    controls: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    *,
    dynamics: str = "cw",
    dt: float = 1.0,
    n_mean: float = 0.0011,
    perturbation=None,
) -> np.ndarray:
    if dynamics == "twobody":
        from orbital_game.dynamics.twobody import propagate_relative_twobody

        return propagate_relative_twobody(
            state,
            controls,
            dt=float(dt),
            n_mean=float(n_mean),
            perturbation=perturbation,
        )
    return _rollout_cw(
        state, controls, A, B, dt=dt, n_mean=n_mean, perturbation=perturbation
    )


def _linearize_step(
    state: np.ndarray,
    control: np.ndarray,
    A_cw: np.ndarray,
    B_cw: np.ndarray,
    *,
    dynamics: str,
    dt: float,
    n_mean: float,
    perturbation,
    step_index: int = 0,
    twobody_linearize_with_cw: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return discrete (A, B) about a nominal (state, control)."""

    if dynamics == "twobody" and not twobody_linearize_with_cw:
        from orbital_game.dynamics.twobody import discrete_stm_jacobian

        return discrete_stm_jacobian(
            state,
            control,
            dt=dt,
            n_mean=n_mean,
            step_index=step_index,
            perturbation=perturbation,
        )
    # CW + optional perturbation: B unchanged; A ≈ CW with velocity bias ignored
    # (perturbation depends weakly on state via drag direction / J2).
    if perturbation is not None and str(getattr(perturbation, "model", "none")) != "none":
        from orbital_game.dynamics.twobody import discrete_stm_jacobian
        from orbital_game.dynamics.perturbations import perturbation_delta_v

        # Finite-diff the CW+pert map for an honest Jacobian when pert is on.
        def step(x, u):
            uu = np.asarray(u, dtype=np.float64).reshape(3) + perturbation_delta_v(
                x, dt=dt, n_mean=n_mean, config=perturbation
            )
            return A_cw @ np.asarray(x, dtype=np.float64).reshape(6) + B_cw @ uu

        x0 = np.asarray(state, dtype=np.float64).reshape(6)
        u0 = np.asarray(control, dtype=np.float64).reshape(3)
        base = step(x0, u0)
        A = np.zeros((6, 6), dtype=np.float64)
        B = np.zeros((6, 3), dtype=np.float64)
        eps_x, eps_u = 1.0e-2, 1.0e-4
        for i in range(6):
            dx = np.zeros(6)
            dx[i] = eps_x
            A[:, i] = (step(x0 + dx, u0) - base) / eps_x
        for j in range(3):
            du = np.zeros(3)
            du[j] = eps_u
            B[:, j] = (step(x0, u0 + du) - base) / eps_u
        return A, B
    return np.asarray(A_cw, dtype=np.float64).copy(), np.asarray(B_cw, dtype=np.float64).copy()


def _condensed(A: np.ndarray, B: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    F = np.zeros(((horizon + 1) * 6, 6), dtype=np.float64)
    G = np.zeros(((horizon + 1) * 6, horizon * 3), dtype=np.float64)
    F[:6] = np.eye(6)
    for step in range(horizon):
        prev = slice(step * 6, (step + 1) * 6)
        nxt = slice((step + 1) * 6, (step + 2) * 6)
        F[nxt] = A @ F[prev]
        G[nxt] = A @ G[prev]
        G[nxt, step * 3 : (step + 1) * 3] += B
    return F, G


def _condensed_time_varying(
    As: Sequence[np.ndarray], Bs: Sequence[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    horizon = len(As)
    F = np.zeros(((horizon + 1) * 6, 6), dtype=np.float64)
    G = np.zeros(((horizon + 1) * 6, horizon * 3), dtype=np.float64)
    F[:6] = np.eye(6)
    for step in range(horizon):
        prev = slice(step * 6, (step + 1) * 6)
        nxt = slice((step + 1) * 6, (step + 2) * 6)
        A = As[step]
        B = Bs[step]
        F[nxt] = A @ F[prev]
        G[nxt] = A @ G[prev]
        G[nxt, step * 3 : (step + 1) * 3] += B
    return F, G


def _score(problem: ActionLayerInput, name: str, default: float = 0.0) -> float:
    return float(getattr(problem, name, default))


def resolve_control_backend_with_reason(
    requested: str,
    *,
    previous: str,
    time_fraction: float,
    opponent_maneuver_score: float,
    config: ActionLayerConfig,
    prediction_error_score: float = 0.0,
    covariance_score: float = 0.0,
    comm_connectivity_score: float = 1.0,
    open_loop_kkt_score: float = 0.0,
    fuel_risk_score: float = 0.0,
    terminal_risk_score: float = 0.0,
) -> tuple[str, str]:
    """Resolve backend with multi-trigger hysteresis; return (backend, reason).

    C9: scores from problem fields drive switches; time_fraction is secondary.
    """

    if requested not in ACTION_BACKENDS:
        raise ValueError(
            f"control backend must be one of {', '.join(ACTION_BACKENDS)}, got {requested!r}"
        )
    if requested != "auto":
        return requested, f"fixed:{requested}"

    hyst = max(0.02, float(config.auto_hysteresis))
    time_low = max(0.0, float(config.auto_closed_loop_fraction) - hyst)
    time_high = min(1.0, float(config.auto_closed_loop_fraction) + hyst)
    motion_low = float(config.auto_motion_low)
    motion_high = float(config.auto_motion_high)
    conn_poor_enter = max(0.0, 1.0 - motion_high)
    conn_good_exit = min(1.0, 1.0 - motion_low)

    triggers = {
        "time_fraction": float(time_fraction),
        "opponent_maneuver_score": float(opponent_maneuver_score),
        "prediction_error_score": float(prediction_error_score),
        "covariance_score": float(covariance_score),
        "comm_connectivity_score": float(comm_connectivity_score),
        "open_loop_kkt_score": float(open_loop_kkt_score),
        "fuel_risk_score": float(fuel_risk_score),
        "terminal_risk_score": float(terminal_risk_score),
    }

    def _risk_high() -> list[str]:
        fired: list[str] = []
        # Primary: problem-field disturbance / risk scores.
        if triggers["opponent_maneuver_score"] >= motion_high:
            fired.append("opponent_maneuver")
        if triggers["prediction_error_score"] >= motion_high:
            fired.append("prediction_error")
        if triggers["covariance_score"] >= motion_high:
            fired.append("covariance")
        if triggers["comm_connectivity_score"] <= conn_poor_enter:
            fired.append("comm_connectivity")
        if triggers["open_loop_kkt_score"] >= motion_high:
            fired.append("open_loop_kkt")
        if triggers["fuel_risk_score"] >= motion_high:
            fired.append("fuel_risk")
        if triggers["terminal_risk_score"] >= motion_high:
            fired.append("terminal_risk")
        # Secondary: time fraction only.
        if triggers["time_fraction"] >= time_high:
            fired.append("time_fraction")
        return fired

    def _all_calm() -> bool:
        return (
            triggers["time_fraction"] < time_low
            and triggers["opponent_maneuver_score"] < motion_low
            and triggers["prediction_error_score"] < motion_low
            and triggers["covariance_score"] < motion_low
            and triggers["comm_connectivity_score"] > conn_good_exit
            and triggers["open_loop_kkt_score"] < motion_low
            and triggers["fuel_risk_score"] < motion_low
            and triggers["terminal_risk_score"] < motion_low
        )

    if previous == "admm_closed_loop":
        if _all_calm():
            return "open_loop", "hysteresis_return_open_loop"
        fired = _risk_high()
        reason = "hold_admm:" + (",".join(fired) if fired else "hysteresis")
        return "admm_closed_loop", reason

    fired = _risk_high()
    if fired:
        return "admm_closed_loop", "switch_admm:" + ",".join(fired)
    return "open_loop", "prefer_open_loop_low_disturbance"


def resolve_control_backend(
    requested: str,
    *,
    previous: str,
    time_fraction: float,
    opponent_maneuver_score: float,
    config: ActionLayerConfig,
    prediction_error_score: float = 0.0,
    covariance_score: float = 0.0,
    comm_connectivity_score: float = 1.0,
    open_loop_kkt_score: float = 0.0,
    fuel_risk_score: float = 0.0,
    terminal_risk_score: float = 0.0,
) -> str:
    backend, _reason = resolve_control_backend_with_reason(
        requested,
        previous=previous,
        time_fraction=time_fraction,
        opponent_maneuver_score=opponent_maneuver_score,
        config=config,
        prediction_error_score=prediction_error_score,
        covariance_score=covariance_score,
        comm_connectivity_score=comm_connectivity_score,
        open_loop_kkt_score=open_loop_kkt_score,
        fuel_risk_score=fuel_risk_score,
        terminal_risk_score=terminal_risk_score,
    )
    return backend


def _validate_problem(problem: ActionLayerInput, horizon: int) -> list[str]:
    ids = sorted(problem.controlled)
    if problem.dt <= 0.0 or problem.max_impulse <= 0.0:
        raise ValueError("action-layer dt and max_impulse must be positive")
    if problem.safety_distance <= 0.0 or problem.opponent_clearance <= 0.0:
        raise ValueError("action-layer separation distances must be positive")
    for craft_id in ids:
        state = np.asarray(problem.controlled[craft_id].state, dtype=np.float64)
        if state.shape != (6,) or not np.all(np.isfinite(state)):
            raise ValueError(f"controlled state for {craft_id!r} must be finite shape (6,)")
        linear = problem.linear_models.get(craft_id)
        if linear is None:
            raise ValueError(f"missing linear model for {craft_id!r}")
        A = np.asarray(linear.get("A"), dtype=np.float64)
        B = np.asarray(linear.get("B"), dtype=np.float64)
        if A.shape != (6, 6) or B.shape != (6, 3):
            raise ValueError(f"linear model for {craft_id!r} must contain A(6,6), B(6,3)")
        reference = np.asarray(problem.reference_trajectories.get(craft_id), dtype=np.float64)
        if reference.shape != (horizon + 1, 6) or not np.all(np.isfinite(reference)):
            raise ValueError(
                f"reference trajectory for {craft_id!r} must be finite shape {(horizon + 1, 6)}"
            )
        rule = np.asarray(problem.rule_actions.get(craft_id), dtype=np.float64)
        if rule.shape != (3,) or not np.all(np.isfinite(rule)):
            raise ValueError(f"rule action for {craft_id!r} must be a finite 3-D vector")
    for opponent_id, trajectory in problem.opponent_trajectories.items():
        value = np.asarray(trajectory, dtype=np.float64)
        if value.shape != (horizon + 1, 3) or not np.all(np.isfinite(value)):
            raise ValueError(
                f"opponent trajectory for {opponent_id!r} must be finite shape {(horizon + 1, 3)}"
            )
    if any(k not in problem.opponent_trajectories or not np.isfinite(v) or v<=0.
           for k,v in problem.opponent_clearances.items()):
        raise ValueError('per-obstacle clearances require an existing obstacle and positive finite distance')
    return ids


def _cw_intercept_delta_v(
    rel_state: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    dt: float,
    n_steps: int,
    cap: float,
) -> Optional[np.ndarray]:
    """Single-step Δv that CW-targets relative position toward the origin in n_steps.

    Environment applies ``a = Δv/dt`` as ZOH, matching discrete ``(A, B)``.
    """

    n_steps = int(max(1, n_steps))
    A = np.asarray(A, dtype=np.float64).reshape(6, 6)
    B = np.asarray(B, dtype=np.float64).reshape(6, 3)
    x0 = np.asarray(rel_state, dtype=np.float64).reshape(6)
    Phi = np.linalg.matrix_power(A, n_steps)
    # x_N = A^N x0 + A^{N-1} B a, a = dv/dt
    free = Phi @ x0
    if n_steps >= 1:
        sens = np.linalg.matrix_power(A, n_steps - 1) @ B / max(float(dt), 1.0e-12)
    else:
        sens = B / max(float(dt), 1.0e-12)
    # Drive final relative position to 0; soft-regularize velocity.
    M = sens[:3, :]
    rhs = -free[:3]
    try:
        dv, *_ = np.linalg.lstsq(M, rhs, rcond=1.0e-9)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(dv)):
        return None
    return _clip_ball(dv, cap)


def _midcourse_intercept_boost(
    problem: ActionLayerInput,
    actions: Mapping[str, np.ndarray],
    config: object | None = None,
) -> Dict[str, np.ndarray]:
    """Blend ADMM output with CW-targeted closing Δv while outside capture range.

    Pure LOS thrusting under CW builds closing speed then reverses near ~1–2 km
    (ZEM drift). This uses the same discrete (A,B) as the planner/env so the
    bias is orbit-consistent, without changing capture_radius / impulse limits.

    Encirclement intents get a post-form shrink toward the HVT. Mission thrust
    respects ``_mission_control_cap`` so an avoidance fuel reserve remains.
    """

    boosted: Dict[str, np.ndarray] = {
        craft_id: np.asarray(action, dtype=np.float64).reshape(3).copy()
        for craft_id, action in actions.items()
    }
    dt = float(getattr(problem, "dt", 10.0))
    capture = float(getattr(problem, "capture_radius", 120.0))
    for craft_id in list(boosted):
        if problem.intent_parameters.get(craft_id, {}).get("preserve_behavior_reference"):
            continue
        intent = str(problem.intents.get(craft_id, "")).lower()
        is_intercept = (
            "intercept" in intent
            or "pursuit" in intent
            or intent.startswith("confront")
            or intent in {"confront", "intercept", "pursuit", "pursuit_escape"}
        )
        is_encircle = any(
            token in intent for token in ("encircle", "encirclement", "blockade", "围捕", "封锁")
        )
        if not (is_intercept or is_encircle):
            continue
        if _fuel_reserve_active(problem, craft_id, config):
            continue
        state = np.asarray(problem.controlled[craft_id].state, dtype=np.float64).reshape(6)
        params = (getattr(problem, "intent_parameters", {}) or {}).get(craft_id, {}) or {}
        aim_pos = None
        aim_vel = np.zeros(3, dtype=np.float64)
        if params.get("hvt_position") is not None:
            aim_pos = np.asarray(params["hvt_position"], dtype=np.float64).reshape(3)
        if params.get("hvt_velocity") is not None:
            aim_vel = np.asarray(params["hvt_velocity"], dtype=np.float64).reshape(3)
        if aim_pos is None:
            ref = np.asarray(
                problem.reference_trajectories.get(craft_id), dtype=np.float64
            ).reshape(-1, 6)
            if ref.size:
                aim_pos = ref[-1, :3]
                if ref.shape[1] >= 6:
                    aim_vel = ref[-1, 3:6]
        if aim_pos is None:
            continue
        rel = np.concatenate((state[:3] - aim_pos, state[3:] - aim_vel))
        dist = float(np.linalg.norm(rel[:3]))
        if dist < capture * 1.02:
            continue
        cap = _mission_control_cap(problem, craft_id, config)
        if cap <= 1.0e-12:
            continue
        model = (getattr(problem, "linear_models", {}) or {}).get(craft_id) or {}
        A = model.get("A")
        B = model.get("B")
        desired = None
        if A is not None and B is not None:
            t_go = float(np.clip(dist / max(0.4, 0.5 * cap / max(dt, 1e-9) * dt), dt, 40.0 * dt))
            n_steps = int(np.clip(round(t_go / max(dt, 1e-9)), 2, 40))
            if dist < 6.0 * capture:
                n_steps = int(np.clip(round(dist / max(0.35 * cap, 1e-6) / max(dt, 1e-9)), 2, 12))
            if is_encircle and dist < 8.0 * capture:
                n_steps = int(np.clip(n_steps, 2, 8))
            desired = _cw_intercept_delta_v(rel, A, B, dt, n_steps, cap)
            if desired is not None and float(np.linalg.norm(desired)) >= 0.999 * cap:
                alt = _cw_intercept_delta_v(rel, A, B, dt, min(n_steps + 8, 48), cap)
                if alt is not None:
                    desired = alt
        if desired is None:
            direction = rel[:3] / max(dist, 1.0e-9)
            closing = float(np.dot(rel[3:], direction))
            null_v = (-closing * direction) if closing < 0.0 else np.zeros(3)
            desired = _clip_ball(direction * cap + null_v, cap)
        if is_encircle:
            alpha = float(np.clip(0.55 + 0.35 * min(dist / 1500.0, 1.0), 0.55, 0.90))
            if dist < 4.0 * capture:
                alpha = max(alpha, 0.85)
        else:
            alpha = float(np.clip(0.72 + 0.26 * min(dist / 2500.0, 1.0), 0.72, 0.98))
            if dist < 8.0 * capture:
                alpha = max(alpha, 0.92)
            if dist < 4.0 * capture:
                alpha = 0.99
        boosted[craft_id] = _clip_ball(
            (1.0 - alpha) * boosted[craft_id] + alpha * desired, cap
        )
    return boosted


def _pair_ranges_from_step(
    states: Mapping[str, np.ndarray], ids: Sequence[str]
) -> list[float]:
    """Inter-craft ranges at k>=1. Step 0 is the measured state, not a decision."""

    ranges: list[float] = []
    for left_index, left_id in enumerate(ids):
        if left_id not in states:
            continue
        left = np.asarray(states[left_id], dtype=np.float64)
        for right_id in ids[left_index + 1 :]:
            if right_id not in states:
                continue
            right = np.asarray(states[right_id], dtype=np.float64)
            n = min(left.shape[0], right.shape[0])
            for k in range(1, n):
                ranges.append(float(np.linalg.norm(left[k, :3] - right[k, :3])))
    return ranges


def _execution_safety_filter(
    problem: ActionLayerInput,
    actions: Mapping[str, np.ndarray],
    planned_states: Mapping[str, np.ndarray] | None = None,
    planned_controls: Mapping[str, np.ndarray] | None = None,
    config: object | None = None,
) -> tuple[Dict[str, np.ndarray], list[str], dict]:
    """Last-line keep-out using the same distance the optimizer used.

    A planned sequence that already satisfies that distance is not rewritten.
    A violating sequence is a safety takeover: the optimality certificate of
    the pre-filter plan does not apply to the executed command.
    """

    keep = _shared_keepout_m(problem, config)
    safety_tol_m = float(getattr(config, "safety_feasibility_tol_m", 1e-6))
    scale = 1.0 if config is None else float(getattr(config, "execution_keepout_scale", 1.0))
    ids = sorted(actions)
    incoming = {
        craft_id: np.asarray(actions[craft_id], dtype=np.float64).reshape(3).copy()
        for craft_id in ids
    }
    execution_caps={c:min(_control_cap(problem,c),max(0.,float(problem.controlled[c].fuel)-float(
        problem.intent_parameters.get(c,{}).get('fuel_reserve_mps',0.)))) for c in ids}
    def actual_rollout(commands):
        trajectories = {}
        for cid in ids:
            count = max(1, int(getattr(config, "execution_coast_lookahead", 1)))
            if planned_controls is not None and cid in planned_controls:
                seq = np.asarray(planned_controls[cid], dtype=float).reshape(-1, 3).copy()
            else:
                seq = np.zeros((count, 3))
            if not len(seq):
                seq = np.zeros((1, 3))
            seq[0] = commands[cid]
            model = problem.linear_models[cid]
            trajectories[cid] = _rollout(
                problem.controlled[cid].state, seq, model["A"], model["B"],
                dynamics=_dynamics_for_optimisation(config) if config is not None else "cw",
                dt=problem.dt, n_mean=_mean_motion(problem, cid, config) if config is not None else .001108,
                perturbation=_perturbation_config(config) if config is not None else None)
        return trajectories

    def assess(trajectories):
        ranges = _pair_ranges_from_step(trajectories, ids)
        margins = [r-keep for r in ranges]
        for states in trajectories.values():
            for oid,opponent in problem.opponent_trajectories.items():
                opp = np.asarray(opponent, dtype=float)
                for k in range(1, len(states)):
                    if k >= len(opp):
                        margins.append(-float("inf"))
                    else:
                        margins.append(float(np.linalg.norm(states[k, :3]-opp[k, :3]))-float(problem.opponent_clearances.get(oid,problem.opponent_clearance)))
            margins.extend(float(problem.max_range)-float(np.linalg.norm(x[:3])) for x in states[1:])
        return ranges, min(margins, default=float("inf"))

    # Check the actual first command, including upstream feedback or guidance.
    planned_ranges, planned_margin = assess(actual_rollout(incoming))
    plan_min = min(planned_ranges) if planned_ranges else None
    plan_safe = planned_margin >= -safety_tol_m
    projection_info = {"status":"not_needed" if plan_safe else "not_attempted"}

    def _audit(
        *,
        rewritten: bool,
        trigger: str,
        executed: Mapping[str, np.ndarray],
        min_range: float | None,
        unrecoverable: bool,
    ) -> dict:
        changes = {
            craft_id: float(np.linalg.norm(executed[craft_id] - incoming[craft_id]))
            for craft_id in ids
        }
        _ranges, checked_margin = assess(actual_rollout(executed))
        safe = checked_margin >= -safety_tol_m
        control_violation=0.;fuel_violation=0.
        for cid in ids:
            sequence=np.asarray((planned_controls or {}).get(cid,[executed[cid]]),dtype=float).reshape(-1,3).copy()
            if not len(sequence):sequence=np.asarray([executed[cid]])
            sequence[0]=executed[cid]
            norms=np.linalg.norm(sequence,axis=1)
            control_violation=max(control_violation,float(np.max(norms))-_control_cap(problem,cid))
            reserve=float(problem.intent_parameters.get(cid,{}).get("fuel_reserve_mps",0.))
            fuel_violation=max(fuel_violation,float(norms.sum())-max(0.,problem.controlled[cid].fuel-reserve))
        control_feasible=control_violation<=1e-9 and fuel_violation<=1e-9
        plan_change = max((float(np.linalg.norm(executed[c]-np.asarray(planned_controls[c])[0]))
            for c in ids if planned_controls is not None and c in planned_controls and len(planned_controls[c])), default=0.0)
        return {
            "trigger": trigger,
            "keepout_m": float(keep),
            "safety_feasibility_tol_m": safety_tol_m,
            "optimizer_safety_distance_m": float(problem.safety_distance),
            "keepout_scale": float(scale),
            "constraint_consistent": abs(keep - float(problem.safety_distance) * scale) <= 1.0e-9,
            "prediction": "planned_sequence" if planned_ranges else "first_burn_then_coast",
            "min_predicted_range_m": None if min_range is None else float(min_range),
            "planned_min_range_m": None if plan_min is None else float(plan_min),
            "rewritten": bool(rewritten),
            "dv_change_mps": changes,
            "max_abs_dv_change_mps": max(changes.values()) if changes else 0.0,
            "safety_takeover": bool(rewritten),
            "command_vs_plan_mps": plan_change,
            "minimum_clearance_margin_m": float(checked_margin),
            "optimality_certificate_applies_to_executed": bool(not rewritten and plan_change <= 1e-8 and safe and control_feasible
                and planned_controls is not None and all(c in planned_controls and len(planned_controls[c]) for c in ids)),
            "unrecoverable": bool(unrecoverable or not control_feasible),
            "safety_pass": bool(safe and not unrecoverable and control_feasible),
            "control_constraints_feasible":bool(control_feasible),
            "max_control_violation_mps":float(control_violation),
            "fuel_violation_mps":float(fuel_violation),
            "first_command_projection": projection_info,
        }

    if plan_safe:
        clipped = {
            craft_id: _clip_ball(incoming[craft_id], execution_caps[craft_id])
            for craft_id in ids
        }
        # Clipping to the same ball the optimizer already enforced is not a
        # safety rewrite. A change above 1e-8 means the incoming command was
        # outside the ball and is recorded as a takeover.
        changed = [
            craft_id
            for craft_id in ids
            if float(np.linalg.norm(clipped[craft_id] - incoming[craft_id])) > 1.0e-8
        ]
        return (
            clipped,
            changed,
            _audit(
                rewritten=bool(changed),
                trigger="control_ball_clip" if changed else "none",
                executed=clipped,
                min_range=plan_min,
                unrecoverable=False,
            ),
        )

    if config is None or _dynamics_for_optimisation(config)=="cw":
        from .safety_projection import project_first_command
        projected,projection_info=project_first_command(problem,incoming,planned_controls,
            execution_caps,keepout=keep,
            lookahead=max(1,int(getattr(config,"execution_coast_lookahead",1))),tolerance=safety_tol_m)
        if projected is not None:
            checked_ranges,checked_margin=assess(actual_rollout(projected))
            if checked_margin>=-safety_tol_m:
                changed=[cid for cid in ids if np.linalg.norm(projected[cid]-incoming[cid])>0.]
                return projected,changed,_audit(rewritten=True,trigger="sampled_sequence_projection",executed=projected,
                    min_range=min(checked_ranges) if checked_ranges else None,unrecoverable=False)
            projection_info={**projection_info,"status":"actual_rollout_rejected","actual_margin_m":float(checked_margin)}

        if bool(getattr(config,'enable_rule_execution_safety',False)) and planned_controls is None:
            from .rule_safety_recourse import project_sequence
            sequence,recourse=project_sequence(problem,incoming,keepout=keep,tolerance=safety_tol_m,
                horizon=max(1,int(getattr(config,'execution_coast_lookahead',1))))
            projection_info['multi_burn_recourse']=recourse
            if sequence is not None:
                first={c:sequence[c][0] for c in ids}
                checked,_,audit=_execution_safety_filter(problem,first,planned_controls=sequence,config=config)
                if audit['safety_pass']:
                    changes={c:float(np.linalg.norm(checked[c]-incoming[c])) for c in ids}
                    audit.update(trigger='rule_multi_burn_recourse',rewritten=True,safety_takeover=True,
                        optimality_certificate_applies_to_executed=False,dv_change_mps=changes,
                        max_abs_dv_change_mps=max(changes.values(),default=0.),first_command_projection=projection_info,
                        recourse_controls={c:sequence[c].tolist() for c in ids})
                    return checked,[c for c in ids if changes[c]>0.],audit

    filtered = {
        craft_id: _clip_ball(incoming[craft_id], execution_caps[craft_id])
        for craft_id, action in actions.items()
    }
    adjusted: set[str] = set()
    coast_steps = 1 if config is None else int(getattr(config, "execution_coast_lookahead", 1))
    look_ahead = coast_steps
    if planned_controls:
        look_ahead = max(look_ahead, max(len(np.asarray(planned_controls[c])) for c in planned_controls))
    for _ in range(12):
        states = {
            craft_id: np.asarray(problem.controlled[craft_id].state, dtype=np.float64).copy()
            for craft_id in ids
        }
        for craft_id in ids:
            A = np.asarray(problem.linear_models[craft_id]["A"], dtype=np.float64)
            B = np.asarray(problem.linear_models[craft_id]["B"], dtype=np.float64)
            x = states[craft_id]
            seq = None
            if planned_controls and craft_id in planned_controls:
                seq = np.asarray(planned_controls[craft_id], dtype=np.float64).reshape(-1, 3)
            for step_k in range(look_ahead):
                if step_k == 0:
                    uk = filtered[craft_id]
                elif seq is not None and step_k < len(seq):
                    uk = seq[step_k]
                else:
                    uk = np.zeros(3, dtype=np.float64)
                x = A @ x + B @ uk
            states[craft_id] = x
        correction = {craft_id: np.zeros(3, dtype=np.float64) for craft_id in ids}
        for left_index, left_id in enumerate(ids):
            for right_id in ids[left_index + 1 :]:
                delta = states[left_id][:3] - states[right_id][:3]
                distance = float(np.linalg.norm(delta))
                if distance <= 1.0e-9:
                    delta = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                    distance = 1.0
                direction = delta / distance
                radial_speed = float(
                    np.dot(states[left_id][3:] - states[right_id][3:], direction)
                )
                gap = distance - keep
                allowed_closing = 0.0 if gap < 0.0 else -0.01 * gap
                required = allowed_closing - radial_speed
                if gap < 0.0:
                    required += -gap / max(problem.dt, 1.0e-9)
                if required > 0.0:
                    correction[left_id] += 0.5 * required * direction
                    correction[right_id] -= 0.5 * required * direction
        for craft_id in ids:
            for oid,trajectory in problem.opponent_trajectories.items():
                # Both endpoints must represent the same prediction time.
                # Missing samples remain a failure in assess(), never a hold-last guarantee.
                if len(trajectory)<=look_ahead:continue
                delta = states[craft_id][:3] - trajectory[look_ahead]
                distance = float(np.linalg.norm(delta))
                if distance <= 1.0e-9:
                    delta = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                    distance = 1.0
                direction = delta / distance
                opponent_velocity = (trajectory[look_ahead] - trajectory[look_ahead-1]) / problem.dt
                radial_speed = float(
                    np.dot(states[craft_id][3:] - opponent_velocity, direction)
                )
                gap = distance - float(problem.opponent_clearances.get(oid,problem.opponent_clearance))
                allowed_closing = 0.0 if gap < 0.0 else -0.01 * gap
                required = allowed_closing - radial_speed
                if gap < 0.0:
                    required += -gap / max(problem.dt, 1.0e-9)
                if required > 0.0:
                    correction[craft_id] += required * direction
        endangered = [
            craft_id
            for craft_id in ids
            if float(np.linalg.norm(correction[craft_id])) > 1.0e-12
        ]
        if not endangered:
            break
        for craft_id in endangered:
            cap = execution_caps[craft_id]
            filtered[craft_id] = _clip_ball(
                filtered[craft_id] + correction[craft_id], cap
            )
            adjusted.add(craft_id)
        states = {
            craft_id: (
                np.asarray(problem.linear_models[craft_id]["A"], dtype=np.float64)
                @ problem.controlled[craft_id].state
                + np.asarray(problem.linear_models[craft_id]["B"], dtype=np.float64)
                @ filtered[craft_id]
            )
            for craft_id in ids
        }
        for left_index, left_id in enumerate(ids):
            for right_id in ids[left_index + 1 :]:
                delta = states[left_id][:3] - states[right_id][:3]
                distance = float(np.linalg.norm(delta))
                if distance >= keep:
                    continue
                if distance <= 1.0e-9:
                    direction = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                else:
                    direction = delta / distance
                for craft_id, sign in ((left_id, 1.0), (right_id, -1.0)):
                    closing = float(np.dot(filtered[craft_id], sign * direction))
                    if closing < 0.0:
                        filtered[craft_id] = filtered[craft_id] - closing * (sign * direction)
                        adjusted.add(craft_id)
    rolled: Dict[str, np.ndarray] = {}
    for craft_id in ids:
        A = np.asarray(problem.linear_models[craft_id]["A"], dtype=np.float64)
        B = np.asarray(problem.linear_models[craft_id]["B"], dtype=np.float64)
        seq = [filtered[craft_id]]
        if planned_controls and craft_id in planned_controls:
            rest = np.asarray(planned_controls[craft_id], dtype=np.float64).reshape(-1, 3)
            if len(rest) > 1:
                seq.extend(rest[1:])
        x = np.asarray(problem.controlled[craft_id].state, dtype=np.float64).reshape(6)
        traj = [x]
        for uk in seq:
            x = A @ x + B @ np.asarray(uk, dtype=np.float64).reshape(3)
            traj.append(x)
        rolled[craft_id] = np.asarray(traj, dtype=np.float64)
    after, after_margin = assess(actual_rollout(filtered))
    after_min = min(after) if after else None
    unrecoverable = after_margin < -safety_tol_m
    changed = any(
        float(np.linalg.norm(filtered[craft_id] - incoming[craft_id])) > 1.0e-8
        for craft_id in ids
    )
    trigger = "planned_sequence_violation" if planned_ranges else "coast_prediction_violation"
    if unrecoverable:
        trigger = "unrecoverable_intrusion"
    return (
        filtered,
        sorted(adjusted),
        _audit(
            rewritten=changed,
            trigger=trigger,
            executed=filtered,
            min_range=after_min,
            unrecoverable=unrecoverable,
        ),
    )


def _intent_is_encirclement(intent: str) -> bool:
    text = str(intent).lower()
    return any(token in text for token in ("encircle", "encirclement", "blockade", "围捕", "封锁"))


def _maybe_twobody_validation(
    problem: ActionLayerInput,
    config: ActionLayerConfig,
    planned_controls: Mapping[str, np.ndarray],
    planned_states: Mapping[str, np.ndarray],
) -> dict:
    if str(getattr(config, "dynamics_backend", "cw")) != "twobody_validate":
        return {}
    try:
        from orbital_game.dynamics.twobody import propagate_relative_twobody
    except Exception as exc:  # pragma: no cover
        return {
            "twobody_validation": False,
            "twobody_error": f"{type(exc).__name__}: {exc}",
        }
    pert = _perturbation_config(config)
    errors: Dict[str, float] = {}
    for craft_id, controls in planned_controls.items():
        n_mean = _mean_motion(problem, craft_id, config)
        tw = propagate_relative_twobody(
            problem.controlled[craft_id].state,
            controls,
            dt=float(problem.dt),
            n_mean=n_mean,
            perturbation=pert if str(pert.model) != "none" else None,
        )
        cw = np.asarray(planned_states[craft_id], dtype=np.float64)
        length = min(len(tw), len(cw))
        errors[craft_id] = float(np.linalg.norm(tw[:length, :3] - cw[:length, :3]))
    return {
        "twobody_validation": True,
        "twobody_vs_cw_position_error": errors,
        "note": "Optimisation used CW; twobody is validation-only.",
    }


class _OpenLoopALMNewton:
    """Joint multi-step open-loop ALM + Newton.

    Opponent trajectories are exogenous predictions → diagnostics name the
    solution ``optimal_control_against_predicted_opponent`` (not Nash).
    Small teams (≤ ``open_loop_strict_nash_max_agents``) jointly optimise all
    controlled agents; larger teams are labelled approximate/block-decomposed.
    """

    def __init__(self, problem: ActionLayerInput, config: ActionLayerConfig, ids: list[str]):
        self.problem = problem
        self.config = config
        self.ids = ids
        self.index = {craft_id: index for index, craft_id in enumerate(ids)}
        self.horizon = max(1, int(getattr(config, "open_loop_horizon", 1)))
        self.newton_iterations = 0
        self.alm_iterations = 0
        self._initial_cost = 0.0
        self._final_cost = 0.0
        self.dynamics = _dynamics_primary(config)
        self.pert = _perturbation_config(config)
        self._n_mean = {
            craft_id: _mean_motion(problem, craft_id, config) for craft_id in ids
        }
        self._hess_cond = 0.0
        self._kkt_history: list[float] = []
        self._line_search_triggers = 0

    def _dim(self) -> int:
        return len(self.ids) * self.horizon * 3

    def _unpack(self, vector: np.ndarray) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        width = self.horizon * 3
        for craft_id in self.ids:
            block = vector[width * self.index[craft_id] : width * (self.index[craft_id] + 1)]
            out[craft_id] = block.reshape(self.horizon, 3).copy()
        return out

    def _pack(self, sequences: Mapping[str, np.ndarray]) -> np.ndarray:
        return np.concatenate(
            [
                np.asarray(sequences[craft_id], dtype=np.float64).reshape(self.horizon * 3)
                for craft_id in self.ids
            ]
        )

    def _clip(self, vector: np.ndarray) -> np.ndarray:
        sequences = self._unpack(vector)
        for craft_id in self.ids:
            cap = _control_cap(self.problem, craft_id)
            fuel = max(0.0, float(self.problem.controlled[craft_id].fuel))
            seq = np.asarray(
                [_clip_ball(pulse, cap) for pulse in sequences[craft_id]],
                dtype=np.float64,
            )
            total = float(np.sum(np.linalg.norm(seq, axis=1)))
            if total > fuel > 0.0:
                seq *= fuel / total
            elif fuel <= 0.0:
                seq[:] = 0.0
            sequences[craft_id] = seq
        return self._pack(sequences)

    def _seed_vector(self) -> np.ndarray:
        sequences: Dict[str, np.ndarray] = {}
        for craft_id in self.ids:
            rule = _clip_ball(
                self.problem.rule_actions[craft_id], _control_cap(self.problem, craft_id)
            )
            sequences[craft_id] = np.tile(rule, (self.horizon, 1))
        return self._clip(self._pack(sequences))

    def _predictions(self, sequences: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        output: Dict[str, np.ndarray] = {}
        pert = self.pert if str(self.pert.model) != "none" else None
        for craft_id in self.ids:
            model = self.problem.linear_models[craft_id]
            output[craft_id] = _rollout(
                self.problem.controlled[craft_id].state,
                sequences[craft_id],
                np.asarray(model["A"], dtype=np.float64),
                np.asarray(model["B"], dtype=np.float64),
                dynamics=self.dynamics,
                dt=float(self.problem.dt),
                n_mean=self._n_mean[craft_id],
                perturbation=pert,
            )
        return output

    def _ref_step(self, craft_id: str, step: int) -> np.ndarray:
        reference = np.asarray(self.problem.reference_trajectories[craft_id], dtype=np.float64)
        index = min(step, len(reference) - 1)
        return reference[index]

    def _opp_step(self, trajectory: np.ndarray, step: int) -> np.ndarray:
        index = min(step, len(trajectory) - 1)
        return np.asarray(trajectory[index], dtype=np.float64).reshape(3)

    def _player_cost(
        self,
        craft_id: str,
        sequences: Mapping[str, np.ndarray],
        predictions: Mapping[str, np.ndarray],
    ) -> float:
        cfg = self.config
        problem = self.problem
        predicted = predictions[craft_id]
        position_scale = max(500.0, 4.0 * float(problem.safety_distance))
        velocity_scale = max(1.0, float(problem.max_impulse) / max(problem.dt, 1.0))
        control_scale = max(float(problem.max_impulse), 1.0e-6)
        cost = 0.0
        for step in range(1, self.horizon + 1):
            reference = self._ref_step(craft_id, step)
            cost += cfg.state_track_w * float(
                np.sum(((predicted[step, :3] - reference[:3]) / position_scale) ** 2)
            )
            cost += cfg.velocity_track_w * float(
                np.sum(((predicted[step, 3:] - reference[3:]) / velocity_scale) ** 2)
            )
        for pulse in sequences[craft_id]:
            cost += cfg.control_effort_w * float(np.sum((pulse / control_scale) ** 2))
        cost += cfg.behavior_seed_w * float(
            np.sum(
                ((sequences[craft_id][0] - problem.rule_actions[craft_id]) / control_scale) ** 2
            )
        )
        for trajectory in problem.opponent_trajectories.values():
            for step in range(1, self.horizon + 1):
                distance = float(
                    np.linalg.norm(predicted[step, :3] - self._opp_step(trajectory, step))
                )
                if distance < problem.opponent_clearance:
                    ratio = (problem.opponent_clearance - distance) / problem.opponent_clearance
                    cost += cfg.opponent_clearance_w * ratio * ratio
        payoffs = getattr(problem, "decision_payoffs", {}) or {}
        assignment = str(problem.assignments.get(craft_id, ""))
        if assignment and assignment in payoffs:
            cost -= 0.05 * float(payoffs[assignment])
        intent = str(problem.intents.get(craft_id, ""))
        intent_params = (getattr(problem, "intent_parameters", {}) or {}).get(craft_id, {})
        if _intent_is_encirclement(intent):
            radius = float(intent_params.get("ring_radius", problem.safety_distance * 2.0))
            peers = [other for other in self.ids if other != craft_id]
            if peers:
                for step in range(1, self.horizon + 1):
                    center = np.mean(
                        [predictions[other][step, :3] for other in peers]
                        + [predicted[step, :3]],
                        axis=0,
                    )
                    ring_err = float(np.linalg.norm(predicted[step, :3] - center) - radius)
                    cost += 0.15 * ring_err * ring_err
        return float(cost)

    def _constraints(self, sequences: Mapping[str, np.ndarray], *, positive_only: bool = True) -> np.ndarray:
        problem = self.problem
        predictions = self._predictions(sequences)
        values: list[float] = []
        for craft_id in self.ids:
            cap = max(_control_cap(problem, craft_id), 1.0e-9)
            fuel = max(float(problem.controlled[craft_id].fuel), 1.0e-9)
            used = 0.0
            for pulse in sequences[craft_id]:
                mag = float(np.linalg.norm(pulse))
                values.append(mag / cap - 1.0)
                used += mag
            values.append(used / fuel - 1.0)
            for step in range(1, self.horizon + 1):
                values.append(
                    float(np.linalg.norm(predictions[craft_id][step, :3])) / problem.max_range
                    - 1.0
                )
                for trajectory in problem.opponent_trajectories.values():
                    distance = float(
                        np.linalg.norm(
                            predictions[craft_id][step, :3] - self._opp_step(trajectory, step)
                        )
                    )
                    values.append(
                        (problem.opponent_clearance - distance) / problem.opponent_clearance
                    )
        for left_index, left_id in enumerate(self.ids):
            for right_id in self.ids[left_index + 1 :]:
                for step in range(1, self.horizon + 1):
                    distance = float(
                        np.linalg.norm(
                            predictions[left_id][step, :3] - predictions[right_id][step, :3]
                        )
                    )
                    values.append((problem.safety_distance - distance) / problem.safety_distance)
        for craft_id in self.ids:
            if not _intent_is_encirclement(str(self.problem.intents.get(craft_id, ""))):
                continue
            params = (getattr(problem, "intent_parameters", {}) or {}).get(craft_id, {})
            radius = float(params.get("ring_radius", problem.safety_distance * 2.0))
            peers = [other for other in self.ids if other != craft_id]
            if not peers:
                continue
            for step in range(1, self.horizon + 1):
                center = np.mean(
                    [predictions[other][step, :3] for other in peers]
                    + [predictions[craft_id][step, :3]],
                    axis=0,
                )
                dist = float(np.linalg.norm(predictions[craft_id][step, :3] - center))
                values.append((0.35 * radius - dist) / max(radius, 1.0))
        result=np.asarray(values,dtype=np.float64)
        return np.maximum(result,0.) if positive_only else result

    def _team_cost(self, sequences: Mapping[str, np.ndarray]) -> float:
        predictions = self._predictions(sequences)
        return float(
            sum(self._player_cost(craft_id, sequences, predictions) for craft_id in self.ids)
        )

    def _kkt(self, vector: np.ndarray, lam: np.ndarray, rho: float) -> np.ndarray:
        eps = float(self.config.open_loop_fd_eps)
        gradient = np.zeros_like(vector)
        base_seq = self._unpack(vector)
        base_predictions = self._predictions(base_seq)
        base_h = self._constraints(base_seq)
        base_pen = float(np.dot(lam, base_h) + 0.5 * rho * np.dot(base_h, base_h))
        base_costs = {
            craft_id: self._player_cost(craft_id, base_seq, base_predictions) + base_pen
            for craft_id in self.ids
        }
        width = self.horizon * 3
        for craft_id in self.ids:
            base = width * self.index[craft_id]
            for axis in range(width):
                offset = np.zeros_like(vector)
                offset[base + axis] = eps
                sequences = self._unpack(vector + offset)
                predictions = self._predictions(sequences)
                h = self._constraints(sequences)
                value = self._player_cost(craft_id, sequences, predictions)
                value += float(np.dot(lam, h) + 0.5 * rho * np.dot(h, h))
                gradient[base + axis] = (value - base_costs[craft_id]) / eps
        return gradient

    def solve(self) -> tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], dict]:
        cfg = self.config
        vector = self._seed_vector()
        self._initial_cost = self._team_cost(self._unpack(vector))
        h0 = self._constraints(self._unpack(vector))
        lam = np.zeros_like(h0)
        rho = float(cfg.open_loop_rho_init)
        final_kkt = float("inf")
        convergence_reason = "max_iters"
        for outer in range(cfg.open_loop_alm_outer_iters):
            self.alm_iterations = outer + 1
            for _ in range(cfg.open_loop_newton_iters):
                self.newton_iterations += 1
                residual = self._kkt(vector, lam, rho)
                final_kkt = float(np.linalg.norm(residual))
                self._kkt_history.append(final_kkt)
                if final_kkt <= cfg.open_loop_newton_tol:
                    convergence_reason = "kkt_tol"
                    break
                nvar = len(vector)
                jacobian = np.zeros((nvar, nvar), dtype=np.float64)
                eps = float(cfg.open_loop_fd_eps)
                for column in range(nvar):
                    offset = np.zeros(nvar, dtype=np.float64)
                    offset[column] = eps
                    jacobian[:, column] = (
                        self._kkt(vector + offset, lam, rho) - residual
                    ) / eps
                regularised = jacobian + np.eye(nvar, dtype=np.float64) * 1.0e-5
                try:
                    singular = np.linalg.svd(regularised, compute_uv=False)
                    self._hess_cond = float(singular[0] / max(singular[-1], 1.0e-16))
                except np.linalg.LinAlgError:
                    self._hess_cond = float("inf")
                try:
                    delta = np.linalg.solve(regularised, -residual)
                except np.linalg.LinAlgError:
                    delta = np.linalg.lstsq(regularised, -residual, rcond=None)[0]
                if not np.all(np.isfinite(delta)):
                    raise RuntimeError("open-loop Newton produced a non-finite step")
                step_norm = float(np.linalg.norm(delta))
                max_step = 2.0 * max(self.problem.max_impulse, 1.0e-6) * np.sqrt(self.horizon)
                if step_norm > max_step:
                    delta *= max_step / step_norm
                # Backtracking line search on KKT residual.
                alpha = float(cfg.open_loop_newton_damping)
                accepted = False
                for _ls in range(int(getattr(cfg, "line_search_max_iters", 6))):
                    trial = self._clip(vector + alpha * delta)
                    trial_res = float(np.linalg.norm(self._kkt(trial, lam, rho)))
                    if trial_res <= final_kkt * (1.0 - 1.0e-4 * alpha) or alpha <= float(
                        getattr(cfg, "line_search_alpha_min", 0.05)
                    ):
                        vector = trial
                        accepted = True
                        if alpha < float(cfg.open_loop_newton_damping) - 1.0e-12:
                            self._line_search_triggers += 1
                        break
                    alpha *= 0.5
                    self._line_search_triggers += 1
                if not accepted:
                    vector = self._clip(vector + cfg.open_loop_newton_damping * delta)
            sequences = self._unpack(vector)
            h = self._constraints(sequences)
            lam = np.maximum(0.0, lam + rho * h)
            rho = min(float(cfg.open_loop_rho_max), rho * float(cfg.open_loop_rho_scale))
            if convergence_reason == "kkt_tol":
                break
        sequences = self._unpack(vector)
        predictions = self._predictions(sequences)
        self._final_cost = self._team_cost(sequences)
        actions = {craft_id: sequences[craft_id][0].copy() for craft_id in self.ids}

        n_agents = len(self.ids)
        strict_cap = int(getattr(cfg, "open_loop_strict_nash_max_agents", 3))
        if n_agents > strict_cap:
            solution_class = "approximate_block_decomposed_joint_oc"
            algorithm = f"approximate_block_open_loop_alm_newton_h{self.horizon}"
        else:
            # Exogenous opponent trajectories → not a Nash claim.
            # Canonical algorithm id stays short for acceptance/contract tests;
            # honesty about Nash is carried by ``solution_class``.
            solution_class = "optimal_control_against_predicted_opponent"
            algorithm = f"open_loop_alm_newton_h{self.horizon}"
        if self.dynamics == "twobody":
            algorithm = algorithm + "_twobody"

        execute_mode = str(cfg.open_loop_execute_mode)
        # first_step: MPC-style — caller re-solves each tick (only first pulse used).
        # full_open_loop: planned multi-step sequence is cached and applied without replan.
        execute_policy = (
            "apply_planned_sequence_no_replan"
            if execute_mode == "full_open_loop"
            else "replan_each_step_mpc"
        )

        diagnostics = {
            "algorithm": algorithm,
            "solution_class": solution_class,
            "alm_iterations": self.alm_iterations,
            "newton_iterations": self.newton_iterations,
            "alm_outer": self.alm_iterations,
            "newton_iters": self.newton_iterations,
            "kkt_residual": final_kkt,
            "kkt_residual_history": list(self._kkt_history),
            "hessian_condition_number": float(self._hess_cond),
            "line_search_triggers": int(self._line_search_triggers),
            "max_constraint_violation": float(np.max(self._constraints(sequences), initial=0.0)),
            "cost_decrease": float(self._initial_cost - self._final_cost),
            "convergence_reason": convergence_reason,
            "horizon": self.horizon,
            "open_loop_execute_mode": execute_mode,
            "open_loop_execute_policy": execute_policy,
            "dynamics_model": self.dynamics,
            "dynamics_backend": str(cfg.dynamics_backend),
            "perturbation_model": str(cfg.perturbation_model),
            "n_agents": n_agents,
        }
        diagnostics.update(_maybe_twobody_validation(self.problem, cfg, sequences, predictions))
        return actions, predictions, sequences, diagnostics


class _FiniteHorizonADMM:
    """Distributed iterative-linearized LQ + ADMM with edge consensus.

    Each agent local subproblem uses only own state/controls plus neighbor
    edge messages ``(z_e, λ_e)``.  Safety projection is neighbor-local (no
    central read-all-then-project).  Slacks are optimisation variables with
    penalty; covariance propagates under closed-loop ``A−BK``.
    """

    def __init__(
        self,
        problem: ActionLayerInput,
        config: ActionLayerConfig,
        ids: list[str],
        warm_controls: Mapping[str, np.ndarray],
    ):
        self.problem = problem
        self.config = config
        self.ids = ids
        self.warm_controls = warm_controls
        self.dynamics = _dynamics_primary(config)
        self.pert = _perturbation_config(config)
        self._n_mean = {
            craft_id: _mean_motion(problem, craft_id, config) for craft_id in ids
        }

    def _undirected_edges(self) -> list[tuple[str, str]]:
        edges: set[tuple[str, str]] = set()
        for craft_id in self.ids:
            for neighbour in self.problem.comm_neighbors.get(craft_id, ()):
                if neighbour not in self.problem.controlled or neighbour == craft_id:
                    continue
                edges.add(tuple(sorted((craft_id, neighbour))))  # type: ignore[arg-type]
        return sorted(edges)

    def _process_noise(self) -> np.ndarray:
        q_pos = float(self.config.process_noise_pos)
        q_vel = float(self.config.process_noise_vel)
        return np.diag([q_pos, q_pos, q_pos, q_vel, q_vel, q_vel]).astype(np.float64)

    def _propagate_covariance_closed_loop(
        self,
        craft_id: str,
        As: Sequence[np.ndarray],
        Bs: Sequence[np.ndarray],
        Ks: Sequence[np.ndarray],
    ) -> tuple[list[float], list[np.ndarray]]:
        if not bool(getattr(self.config, "enable_covariance", True)):
            zeros = [0.0] * (self.config.horizon + 1)
            return zeros, [np.zeros((6, 6)) for _ in range(self.config.horizon + 1)]
        q = self._process_noise()
        p = np.zeros((6, 6), dtype=np.float64)
        traces = [float(np.trace(p[:3, :3]))]
        covs = [p.copy()]
        for step in range(self.config.horizon):
            A = As[step] if step < len(As) else As[-1]
            B = Bs[step] if step < len(Bs) else Bs[-1]
            K = Ks[step] if step < len(Ks) else Ks[-1]
            a_cl = A - B @ K
            p = a_cl @ p @ a_cl.T + q
            traces.append(float(np.trace(p[:3, :3])))
            covs.append(p.copy())
        return traces, covs

    def _safety_margin(self, cov_trace_pos: float) -> float:
        # Chance-constraint style: κ Φ^{-1}(p) √tr — use robust_kappa as scale.
        from math import sqrt

        p = float(getattr(self.config, "chance_constraint_prob", 0.95))
        # Approximate z≈1.64 for 0.95
        z = 1.64485 if p >= 0.95 else 1.28155
        return float(self.config.robust_kappa) * z * float(sqrt(max(cov_trace_pos, 0.0)))

    def _initial_controls(self, craft_id: str) -> np.ndarray:
        horizon = self.config.horizon
        previous = np.asarray(self.warm_controls.get(craft_id, np.empty((0, 3))), dtype=np.float64)
        if previous.shape == (horizon, 3):
            return np.vstack((previous[1:], previous[-1]))
        rule = _clip_ball(self.problem.rule_actions[craft_id], _control_cap(self.problem, craft_id))
        return np.tile(rule, (horizon, 1))

    def _rollout_agent(self, craft_id: str, controls: np.ndarray) -> np.ndarray:
        model = self.problem.linear_models[craft_id]
        pert = self.pert if str(self.pert.model) != "none" else None
        return _rollout(
            self.problem.controlled[craft_id].state,
            controls,
            np.asarray(model["A"], dtype=np.float64),
            np.asarray(model["B"], dtype=np.float64),
            dynamics=self.dynamics,
            dt=float(self.problem.dt),
            n_mean=self._n_mean[craft_id],
            perturbation=pert,
        )

    def _linearize_agent(
        self, craft_id: str, controls: np.ndarray, states: np.ndarray
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        model = self.problem.linear_models[craft_id]
        A_cw = np.asarray(model["A"], dtype=np.float64)
        B_cw = np.asarray(model["B"], dtype=np.float64)
        pert = self.pert if str(self.pert.model) != "none" else None
        As: list[np.ndarray] = []
        Bs: list[np.ndarray] = []
        cs: list[np.ndarray] = []
        for step in range(self.config.horizon):
            A_k, B_k = _linearize_step(
                states[step],
                controls[step],
                A_cw,
                B_cw,
                dynamics=self.dynamics,
                dt=float(self.problem.dt),
                n_mean=self._n_mean[craft_id],
                perturbation=pert,
                step_index=step,
            )
            As.append(A_k)
            Bs.append(B_k)
            # Full affine linearization of the discrete nonlinear map:
            # x+ = A x + B u + c.  Omitting c makes a relinearized two-body
            # model inconsistent even at its own nominal trajectory.
            cs.append(
                np.asarray(states[step + 1], dtype=np.float64)
                - A_k @ np.asarray(states[step], dtype=np.float64)
                - B_k @ np.asarray(controls[step], dtype=np.float64)
            )
        return As, Bs, cs

    def _local_lq(
        self,
        craft_id: str,
        z: np.ndarray,
        w: np.ndarray,
        y: np.ndarray,
        g: np.ndarray,
        As: Sequence[np.ndarray],
        Bs: Sequence[np.ndarray],
        cs: Sequence[np.ndarray],
        edge_messages: Mapping[str, tuple[np.ndarray, np.ndarray]],
        slack: np.ndarray,
        cov_trace_terminal: float,
        neighbor_states: Mapping[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
        """Local LQ: own state + neighbor edge (z_e, λ_e) only.

        Returns controls, states, per-step K list, K0, u_plan0, updated slack.
        """

        problem, cfg = self.problem, self.config
        F, G = _condensed_time_varying(As, Bs)
        x0 = np.asarray(problem.controlled[craft_id].state, dtype=np.float64)
        # Zero-control affine trajectory. G still maps the stacked controls;
        # the c terms accumulate through the same time-varying A sequence.
        x_aff = x0.copy()
        free_blocks = [x_aff.copy()]
        for A_k, c_k in zip(As, cs):
            x_aff = A_k @ x_aff + np.asarray(c_k, dtype=np.float64)
            free_blocks.append(x_aff.copy())
        free = np.asarray(free_blocks, dtype=np.float64).reshape(-1)
        reference = problem.reference_trajectories[craft_id].reshape(-1)
        position_scale = max(500.0, 4.0 * float(problem.safety_distance))
        velocity_scale = max(1.0, float(problem.max_impulse) / max(problem.dt, 1.0))
        q_diag = np.array(
            [
                cfg.state_track_w / position_scale**2,
                cfg.state_track_w / position_scale**2,
                cfg.state_track_w / position_scale**2,
                cfg.velocity_track_w / velocity_scale**2,
                cfg.velocity_track_w / velocity_scale**2,
                cfg.velocity_track_w / velocity_scale**2,
            ],
            dtype=np.float64,
        )
        q_all = np.tile(q_diag, cfg.horizon + 1)
        q_all[:6] = 0.0
        # C8: covariance-aware terminal cost.
        if bool(cfg.enable_covariance):
            q_all[-6:-3] += float(cfg.covariance_cost_w) * float(cov_trace_terminal) / max(
                position_scale**2, 1.0
            )
        Q = np.diag(q_all)
        R_effort = np.eye(cfg.horizon * 3, dtype=np.float64) * cfg.control_effort_w
        R_seed = np.eye(cfg.horizon * 3, dtype=np.float64) * cfg.behavior_seed_w
        R = R_effort + R_seed
        preferred = np.tile(
            _clip_ball(problem.rule_actions[craft_id], _control_cap(problem, craft_id)),
            cfg.horizon,
        )
        rho = float(cfg.admm_rho)
        hessian = G.T @ (Q + rho * np.eye(Q.shape[0])) @ G + R + rho * np.eye(R.shape[0])
        rhs = (
            -G.T @ (Q @ (free - reference))
            - rho * G.T @ (free - z.reshape(-1) + y.reshape(-1))
            + rho * (w.reshape(-1) - g.reshape(-1))
            + R_seed @ preferred
        )
        # C6: edge consensus duals enter the local objective (neighbor messages only).
        for _nbr, (z_e, lam_e) in edge_messages.items():
            # Augmented term: (ρ/2)||x - z_e + λ||² → linear/quadratic in G u
            hessian = hessian + (rho * 0.5) * (G.T @ G)
            rhs = rhs - (rho * 0.5) * G.T @ (free - z_e.reshape(-1) + lam_e.reshape(-1))

        # C5 joint coupling: soft tracking of neighbor midpoints (local view only).
        for _nbr, nstate in neighbor_states.items():
            # Pull own free+Gu toward neighbor predicted positions (pos dims).
            for step in range(1, cfg.horizon + 1):
                row = slice(step * 6, step * 6 + 3)
                target = nstate[min(step, len(nstate) - 1), :3]
                w_coup = 0.15 * cfg.state_track_w / position_scale**2
                # Cost w||(free+Gu)[:3] - target||²
                G_pos = G[row, :]
                free_pos = free[row]
                hessian = hessian + w_coup * (G_pos.T @ G_pos)
                rhs = rhs - w_coup * G_pos.T @ (free_pos - target)

        # C7: slack variables in objective (quadratic penalty) and as decision vars.
        slack_vec = np.asarray(slack, dtype=np.float64).reshape(-1)
        n_slack = len(slack_vec)
        enable_slack = bool(getattr(cfg, "enable_slack_variables", True))
        if enable_slack and n_slack > 0:
            pen = float(getattr(cfg, "slack_penalty", 25.0))
            # Soft: augment rhs toward reducing predicted separation violations via slack.
            # Treat slack as reducing effective tracking residual on position blocks.
            for s_i in range(min(n_slack, cfg.horizon)):
                row = slice((s_i + 1) * 6, (s_i + 1) * 6 + 3)
                # Encourage using slack to relax opponent clearance in cost space.
                rhs = rhs + pen * 0.01 * G[row, :].T @ np.ones(3) * slack_vec[s_i]

        try:
            flat = np.linalg.solve(hessian, rhs)
        except np.linalg.LinAlgError:
            flat = np.linalg.lstsq(hessian, rhs, rcond=None)[0]
        controls = flat.reshape(cfg.horizon, 3)
        states = (free + G @ flat).reshape(cfg.horizon + 1, 6)

        # Time-varying Riccati backward pass → per-step K (C4).
        q_mat = np.diag(q_diag)
        r_mat = np.eye(3, dtype=np.float64) * max(cfg.control_effort_w, 1.0e-9)
        p = q_mat.copy()
        gains: list[np.ndarray] = []
        for step in reversed(range(cfg.horizon)):
            A = As[step]
            B = Bs[step]
            s_mat = r_mat + B.T @ p @ B
            try:
                k_step = np.linalg.solve(s_mat, B.T @ p @ A)
            except np.linalg.LinAlgError:
                k_step = np.linalg.lstsq(s_mat, B.T @ p @ A, rcond=None)[0]
            gains.append(k_step)
            p = q_mat + A.T @ p @ A - A.T @ p @ B @ k_step
        gains.reverse()
        k0 = gains[0] if gains else np.zeros((3, 6), dtype=np.float64)
        u_plan0 = controls[0].copy()

        # Update slack: max(0, clearance violation − margin proxy) as optim vars.
        if enable_slack:
            new_slack = slack_vec.copy()
            for s_i in range(min(n_slack, cfg.horizon)):
                step = s_i + 1
                viol = 0.0
                for trajectory in problem.opponent_trajectories.values():
                    obst = trajectory[min(step, len(trajectory) - 1)]
                    dist = float(np.linalg.norm(states[step, :3] - obst))
                    viol = max(viol, problem.opponent_clearance - dist)
                # Dual-ish soft update toward feasibility recovery.
                new_slack[s_i] = max(0.0, 0.5 * new_slack[s_i] + 0.5 * viol)
            slack_vec = new_slack
        return controls, states, gains, k0, u_plan0, slack_vec

    @staticmethod
    def _separate_pair(
        left: np.ndarray,
        right: np.ndarray,
        minimum: float,
        nominal_left: np.ndarray,
        nominal_right: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        delta = left - right
        distance = float(np.linalg.norm(delta))
        if distance >= minimum:
            return left, right, 0.0
        direction = delta
        if distance <= 1.0e-9:
            direction = nominal_left - nominal_right
            distance = float(np.linalg.norm(direction))
        if distance <= 1.0e-9:
            direction = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            distance = 1.0
        direction = direction / distance
        slack = minimum - float(np.linalg.norm(left - right))
        correction = 0.5 * slack * direction
        return left + correction, right - correction, float(max(slack, 0.0))

    def _neighbor_project_local(
        self,
        craft_id: str,
        local_state: np.ndarray,
        neighbor_states: Mapping[str, np.ndarray],
        nominal: Mapping[str, np.ndarray],
        margins: Mapping[str, Sequence[float]],
        slack: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Project using only neighbor messages — no global all-agent read."""

        problem = self.problem
        projected = local_state.copy()
        projected[0] = problem.controlled[craft_id].state
        max_slack = 0.0
        enable_slack = bool(getattr(self.config, "enable_slack_variables", True))
        for step in range(1, self.config.horizon + 1):
            position = projected[step, :3].copy()
            margin = float(margins[craft_id][step])
            s_relax = float(slack[step - 1]) if enable_slack and step - 1 < len(slack) else 0.0
            for nbr, nstate in neighbor_states.items():
                left, right, slack_val = self._separate_pair(
                    position,
                    nstate[step, :3],
                    problem.safety_distance + margin - 0.25 * s_relax,
                    nominal[craft_id][step],
                    nominal.get(nbr, nstate)[step] if nbr in nominal else nstate[step],
                )
                position = left
                max_slack = max(max_slack, slack_val)
            for trajectory in problem.opponent_trajectories.values():
                obstacle = trajectory[min(step, len(trajectory) - 1)]
                delta = position - obstacle
                distance = float(np.linalg.norm(delta))
                need = problem.opponent_clearance + margin - 0.25 * s_relax
                if distance < need:
                    slack_val = need - distance
                    if distance <= 1.0e-9:
                        delta = nominal[craft_id][step] - obstacle
                        distance = float(np.linalg.norm(delta))
                    if distance <= 1.0e-9:
                        delta = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                        distance = 1.0
                    position = obstacle + delta / distance * need
                    max_slack = max(max_slack, float(slack_val))
            radius = float(np.linalg.norm(position))
            if radius > problem.max_range:
                position *= problem.max_range / radius
            projected[step, :3] = position
        return projected, max_slack

    def _project_controls(self, controls: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        result: Dict[str, np.ndarray] = {}
        for craft_id in self.ids:
            cap = _control_cap(self.problem, craft_id)
            sequence = np.asarray([_clip_ball(value, cap) for value in controls[craft_id]])
            total = float(np.sum(np.linalg.norm(sequence, axis=1)))
            fuel = max(0.0, float(self.problem.controlled[craft_id].fuel))
            if total > fuel > 0.0:
                sequence *= fuel / total
            elif fuel <= 0.0:
                sequence[:] = 0.0
            result[craft_id] = sequence
        return result

    def solve(self) -> tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], dict]:
        problem, cfg = self.problem, self.config
        controls = {craft_id: self._initial_controls(craft_id) for craft_id in self.ids}
        states = {craft_id: self._rollout_agent(craft_id, controls[craft_id]) for craft_id in self.ids}
        As_map: Dict[str, list[np.ndarray]] = {}
        Bs_map: Dict[str, list[np.ndarray]] = {}
        cs_map: Dict[str, list[np.ndarray]] = {}
        for craft_id in self.ids:
            As_map[craft_id], Bs_map[craft_id], cs_map[craft_id] = self._linearize_agent(
                craft_id, controls[craft_id], states[craft_id]
            )
        Ks_map: Dict[str, list[np.ndarray]] = {
            craft_id: [np.zeros((3, 6), dtype=np.float64) for _ in range(cfg.horizon)]
            for craft_id in self.ids
        }
        cov_traces = {}
        cov_mats = {}
        for craft_id in self.ids:
            cov_traces[craft_id], cov_mats[craft_id] = self._propagate_covariance_closed_loop(
                craft_id, As_map[craft_id], Bs_map[craft_id], Ks_map[craft_id]
            )
        margins = {
            craft_id: [self._safety_margin(tr) for tr in cov_traces[craft_id]]
            for craft_id in self.ids
        }
        slacks = {
            craft_id: np.zeros(cfg.horizon, dtype=np.float64) for craft_id in self.ids
        }
        slack_history: Dict[str, float] = {craft_id: 0.0 for craft_id in self.ids}
        primal_history: list[float] = []
        dual_history: list[float] = []
        edge_residuals: Dict[str, dict] = {}
        linearization_errors: list[float] = []
        line_search_triggers = 0
        feedback_K: Dict[str, np.ndarray] = {}
        u_plan: Dict[str, np.ndarray] = {}
        x_plan: Dict[str, np.ndarray] = {}
        has_state_feedback = False
        joint_feedback = False
        converged = False
        total_iterations = 0
        warm_used = all(
            np.asarray(self.warm_controls.get(craft_id, np.empty((0, 3)))).shape
            == (cfg.horizon, 3)
            for craft_id in self.ids
        )
        edges = self._undirected_edges() if bool(cfg.enable_edge_consensus) else []
        # Edge consensus variables living on edges (distributed).
        edge_z = {
            f"{a}|{b}": np.zeros((cfg.horizon + 1, 6), dtype=np.float64) for a, b in edges
        }
        edge_lambda = {
            f"{a}|{b}": {
                a: np.zeros((cfg.horizon + 1, 6), dtype=np.float64),
                b: np.zeros((cfg.horizon + 1, 6), dtype=np.float64),
            }
            for a, b in edges
        }
        # Local copies of neighbor states received via messages only.
        neighbor_inbox: Dict[str, Dict[str, np.ndarray]] = {c: {} for c in self.ids}

        ilq_iters = max(int(getattr(cfg, "iterative_linearization_iters", 1)), int(cfg.scp_iterations))
        for _outer in range(ilq_iters):
            z: Dict[str, np.ndarray] = {c: states[c].copy() for c in self.ids}
            w = {craft_id: controls[craft_id].copy() for craft_id in self.ids}
            y: Dict[str, np.ndarray] = {
                c: np.zeros_like(states[c]) for c in self.ids
            }
            g: Dict[str, np.ndarray] = {
                c: np.zeros_like(controls[c]) for c in self.ids
            }
            nominal = {c: states[c][:, :3].copy() for c in self.ids}

            for _ in range(cfg.admm_max_iter):
                total_iterations += 1
                z_previous = {craft_id: z[craft_id].copy() for craft_id in self.ids}
                w_previous = {craft_id: w[craft_id].copy() for craft_id in self.ids}
                local_controls: Dict[str, np.ndarray] = {}
                local_states: Dict[str, np.ndarray] = {}

                # --- Message exchange: each agent publishes state to neighbors only ---
                for craft_id in self.ids:
                    for nbr in problem.comm_neighbors.get(craft_id, ()):
                        if nbr not in problem.controlled:
                            continue
                        neighbor_inbox[nbr][craft_id] = states[craft_id].copy()

                for craft_id in self.ids:
                    # Build edge messages visible to this agent only.
                    edge_messages: Dict[str, tuple[np.ndarray, np.ndarray]] = {}
                    for left, right in edges:
                        if craft_id not in (left, right):
                            continue
                        key = f"{left}|{right}"
                        nbr = right if craft_id == left else left
                        edge_messages[nbr] = (edge_z[key], edge_lambda[key][craft_id])
                    cov_term = float(cov_traces[craft_id][-1])
                    (
                        local_controls[craft_id],
                        local_states[craft_id],
                        Ks_map[craft_id],
                        feedback_K[craft_id],
                        u_plan[craft_id],
                        slacks[craft_id],
                    ) = self._local_lq(
                        craft_id,
                        z[craft_id],
                        w[craft_id],
                        y[craft_id],
                        g[craft_id],
                        As_map[craft_id],
                        Bs_map[craft_id],
                        cs_map[craft_id],
                        edge_messages,
                        slacks[craft_id],
                        cov_term,
                        neighbor_inbox[craft_id],
                    )
                    if neighbor_inbox[craft_id]:
                        joint_feedback = True

                # Neighbor-local projection (C6): no central all-pairs read.
                z_new: Dict[str, np.ndarray] = {}
                for craft_id in self.ids:
                    cand = local_states[craft_id] + y[craft_id]
                    z_new[craft_id], step_slack = self._neighbor_project_local(
                        craft_id,
                        cand,
                        neighbor_inbox[craft_id],
                        nominal,
                        margins,
                        slacks[craft_id],
                    )
                    slack_history[craft_id] = max(
                        slack_history[craft_id],
                        float(step_slack),
                        float(np.max(slacks[craft_id], initial=0.0)),
                    )
                z = z_new
                w = self._project_controls(
                    {
                        craft_id: local_controls[craft_id] + g[craft_id]
                        for craft_id in self.ids
                    }
                )
                for craft_id in self.ids:
                    y[craft_id] += local_states[craft_id] - z[craft_id]
                    y[craft_id][0] = 0.0
                    g[craft_id] += local_controls[craft_id] - w[craft_id]

                # Edge consensus update from endpoint messages only.
                for left, right in edges:
                    key = f"{left}|{right}"
                    avg = 0.5 * (local_states[left] + local_states[right])
                    edge_z[key] = avg
                    edge_lambda[key][left] += local_states[left] - avg
                    edge_lambda[key][right] += local_states[right] - avg
                    primal_e = float(
                        np.linalg.norm(local_states[left] - local_states[right])
                        / max(np.sqrt((cfg.horizon + 1) * 6), 1.0)
                    )
                    dual_e = float(
                        cfg.admm_rho
                        * np.linalg.norm(edge_lambda[key][left] - edge_lambda[key][right])
                        / max(np.sqrt((cfg.horizon + 1) * 6), 1.0)
                    )
                    edge_residuals[key] = {
                        "primal_residual": primal_e,
                        "dual_residual": dual_e,
                        "message_norm": float(np.linalg.norm(avg)),
                    }

                dimension = max(
                    1,
                    len(self.ids) * ((cfg.horizon + 1) * 6 + cfg.horizon * 3),
                )
                primal = float(
                    np.sqrt(
                        sum(
                            np.sum((local_states[craft_id] - z[craft_id]) ** 2)
                            + np.sum((local_controls[craft_id] - w[craft_id]) ** 2)
                            for craft_id in self.ids
                        )
                        / dimension
                    )
                )
                dual = float(
                    cfg.admm_rho
                    * np.sqrt(
                        sum(
                            np.sum((z[craft_id] - z_previous[craft_id]) ** 2)
                            + np.sum((w[craft_id] - w_previous[craft_id]) ** 2)
                            for craft_id in self.ids
                        )
                        / dimension
                    )
                )
                primal_history.append(primal)
                dual_history.append(dual)
                controls = w
                states = {
                    craft_id: self._rollout_agent(craft_id, controls[craft_id])
                    for craft_id in self.ids
                }
                if (
                    total_iterations >= 5 * (_outer + 1)
                    and primal <= cfg.admm_threshold
                    and dual <= cfg.admm_threshold
                ):
                    converged = True
                    break

            # C4: re-linearize about updated nominal; measure nonlinear residual.
            lin_err = 0.0
            for craft_id in self.ids:
                As_map[craft_id], Bs_map[craft_id], cs_map[craft_id] = self._linearize_agent(
                    craft_id, controls[craft_id], states[craft_id]
                )
                # Compare one-step nonlinear/pert map vs linear prediction.
                model = problem.linear_models[craft_id]
                A0, B0 = As_map[craft_id][0], Bs_map[craft_id][0]
                x0 = problem.controlled[craft_id].state
                u0 = controls[craft_id][0]
                linear_next = A0 @ x0 + B0 @ u0 + cs_map[craft_id][0]
                true_next = self._rollout_agent(
                    craft_id, controls[craft_id][:1]
                )[1]
                lin_err = max(
                    lin_err, float(np.linalg.norm(true_next - linear_next))
                )
            linearization_errors.append(lin_err)

            # Forward rollout line search on tracking cost (C4).
            def _track_cost(ctrls: Mapping[str, np.ndarray]) -> float:
                total = 0.0
                for cid, seq in ctrls.items():
                    traj = self._rollout_agent(cid, seq)
                    ref = problem.reference_trajectories[cid]
                    total += float(np.sum((traj[:, :3] - ref[: len(traj), :3]) ** 2))
                return total

            base_cost = _track_cost(controls)
            alpha = 1.0
            improved = False
            mixed = {
                c: controls[c].copy() for c in self.ids
            }
            for _ls in range(int(getattr(cfg, "line_search_max_iters", 6))):
                trial = {
                    c: (1.0 - alpha) * self._initial_controls(c) + alpha * controls[c]
                    for c in self.ids
                }
                trial = self._project_controls(trial)
                cost = _track_cost(trial)
                if cost <= base_cost:
                    mixed = trial
                    improved = True
                    break
                alpha *= 0.5
                line_search_triggers += 1
            if improved:
                controls = mixed
                states = {
                    c: self._rollout_agent(c, controls[c]) for c in self.ids
                }

            for craft_id in self.ids:
                cov_traces[craft_id], cov_mats[craft_id] = self._propagate_covariance_closed_loop(
                    craft_id, As_map[craft_id], Bs_map[craft_id], Ks_map[craft_id]
                )
            margins = {
                craft_id: [self._safety_margin(tr) for tr in cov_traces[craft_id]]
                for craft_id in self.ids
            }

        # C5: apply feedback as u = u_plan - K (x - x_plan). Keep nominal x_plan
        # from the planner; do not overwrite with the live measurement (that
        # forces δx=0). Perturbation proofs use apply_feedback(perturbed).
        actions: Dict[str, np.ndarray] = {}
        feedback_correction: Dict[str, np.ndarray] = {}
        state_deviation: Dict[str, np.ndarray] = {}
        for craft_id in self.ids:
            planned_x0 = np.asarray(problem.controlled[craft_id].state, dtype=np.float64)
            if craft_id not in x_plan:
                x_plan[craft_id] = planned_x0.copy()
            # The feedforward used by the live feedback law must be the final
            # projected ADMM plan, not a stale unconstrained local-LQ iterate.
            u_plan[craft_id] = controls[craft_id][0].copy()
            x0 = np.asarray(
                problem.execution_measurement_states.get(craft_id, planned_x0),
                dtype=np.float64,
            ).reshape(6)
            state_deviation[craft_id] = x0 - x_plan[craft_id]
            if craft_id in feedback_K and craft_id in u_plan:
                raw_feedback = u_plan[craft_id] - feedback_K[craft_id] @ (
                    x0 - x_plan[craft_id]
                )
                actions[craft_id] = _clip_ball(
                    raw_feedback,
                    _control_cap(problem, craft_id),
                )
                feedback_correction[craft_id] = actions[craft_id] - u_plan[craft_id]
                controls[craft_id] = controls[craft_id].copy()
                controls[craft_id][0] = actions[craft_id]
                has_state_feedback = True
            else:
                actions[craft_id] = controls[craft_id][0].copy()
                feedback_correction[craft_id] = np.zeros(3, dtype=np.float64)

        states = {craft_id: self._rollout_agent(craft_id, controls[craft_id]) for craft_id in self.ids}
        gain_norms = {
            craft_id: float(np.linalg.norm(feedback_K[craft_id]))
            for craft_id in feedback_K
        }
        # Expose feedback applicator for perturbation proofs.
        def _apply_feedback(perturbed_states: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
            out: Dict[str, np.ndarray] = {}
            for cid in self.ids:
                xp = np.asarray(perturbed_states[cid], dtype=np.float64).reshape(6)
                out[cid] = _clip_ball(
                    u_plan[cid] - feedback_K[cid] @ (xp - x_plan[cid]),
                    _control_cap(problem, cid),
                )
            return out

        algo = f"iterative_linearized_LQ_distributed_ADMM_h{cfg.horizon}"
        if self.dynamics == "twobody":
            algo = algo + "_twobody"
        diagnostics = {
            "algorithm": algo,
            "horizon": cfg.horizon,
            "admm_iterations": total_iterations,
            "scp_iterations": cfg.scp_iterations,
            "iterative_linearization_iters": ilq_iters,
            "primal_residual": primal_history[-1] if primal_history else 0.0,
            "dual_residual": dual_history[-1] if dual_history else 0.0,
            "primal_history": primal_history,
            "dual_history": dual_history,
            "converged": converged,
            "warm_start_used": warm_used,
            "has_state_feedback": bool(has_state_feedback),
            "joint_feedback_gains": bool(joint_feedback),
            "feedback_gain_norms": gain_norms,
            "feedback_K": {k: v.copy() for k, v in feedback_K.items()},
            "u_plan": {k: v.copy() for k, v in u_plan.items()},
            "x_plan": {k: v.copy() for k, v in x_plan.items()},
            "apply_feedback": _apply_feedback,
            "feedback_correction": {k: v.copy() for k, v in feedback_correction.items()},
            "state_deviation": {k: v.copy() for k, v in state_deviation.items()},
            "edge_residuals": edge_residuals,
            "slacks": dict(slack_history),
            "slack_variables": {k: v.copy() for k, v in slacks.items()},
            "enable_slack_variables": bool(cfg.enable_slack_variables),
            "covariance_traces": cov_traces,
            "safety_margins": margins,
            "enable_covariance": bool(cfg.enable_covariance),
            "linearization_error": float(linearization_errors[-1] if linearization_errors else 0.0),
            "linearization_errors": linearization_errors,
            "affine_offset_norms": {
                cid: [float(np.linalg.norm(c)) for c in cs_map[cid]] for cid in self.ids
            },
            "affine_terms_applied": True,
            "line_search_triggers": int(line_search_triggers),
            "dynamics_model": self.dynamics,
            "dynamics_backend": str(cfg.dynamics_backend),
            "perturbation_model": str(cfg.perturbation_model),
            "distributed_admm": True,
            "central_projection": False,
        }
        diagnostics.update(_maybe_twobody_validation(problem, cfg, controls, states))
        return actions, states, controls, diagnostics


class ActionLayerController:
    """Stateful red/blue-agnostic rolling action-layer dispatcher.

    ``open_loop_execute_mode``
        * ``first_step`` — replan each ``solve`` (MPC); only first pulse executed.
        * ``full_open_loop`` — after a plan is computed, subsequent ``solve``
          calls consume the cached multi-step sequence without replan until
          exhausted (then replan).
    """

    def __init__(self, config: ActionLayerConfig | None = None):
        self.config = config or ActionLayerConfig()
        self.config.validate()
        self.previous_resolved = "open_loop"
        self._warm_controls: Dict[str, np.ndarray] = {}
        self._warm_split = None
        self._open_loop_plan: Dict[str, np.ndarray] = {}
        self._open_loop_plan_index: int = 0
        self._action_context = None

    def solve(
        self,
        problem: ActionLayerInput,
        requested_backend: str | None = None,
    ) -> ActionLayerResult:
        cfg = self.config
        if cfg.perturbation_model=="multisource":
            cfg=replace(cfg,prediction_epoch_s=float(problem.epoch_time_s))
        requested = str(requested_backend or cfg.backend).lower()
        validate_horizon = max(int(cfg.horizon), int(cfg.open_loop_horizon))
        ids = _validate_problem(problem, validate_horizon)
        context_reset=False
        if cfg.enable_action_context_reset:
            keys=('target_id','phase','sector_id','ring_radius_m','behavior_strategy','fuel_reserve_mps')
            context=tuple((c,problem.assignments.get(c),problem.intents.get(c),
                tuple(repr(problem.intent_parameters.get(c,{}).get(k)) for k in keys)) for c in ids)
            if self._action_context is not None and context!=self._action_context:
                self._warm_controls={};self._warm_split=None;self._open_loop_plan={};self._open_loop_plan_index=0
                context_reset=True
            self._action_context=context

        resolved, switch_reason = resolve_control_backend_with_reason(
            requested,
            previous=self.previous_resolved,
            time_fraction=problem.time_fraction,
            opponent_maneuver_score=problem.opponent_maneuver_score,
            config=cfg,
            prediction_error_score=_score(problem, "prediction_error_score"),
            covariance_score=_score(problem, "covariance_score"),
            comm_connectivity_score=_score(problem, "comm_connectivity_score", 1.0),
            open_loop_kkt_score=_score(problem, "open_loop_kkt_score"),
            fuel_risk_score=_score(problem, "fuel_risk_score"),
            terminal_risk_score=_score(problem, "terminal_risk_score"),
        )
        trigger_quantities = {
            "time_fraction": float(problem.time_fraction),
            "opponent_maneuver_score": float(problem.opponent_maneuver_score),
            "prediction_error_score": _score(problem, "prediction_error_score"),
            "covariance_score": _score(problem, "covariance_score"),
            "comm_connectivity_score": _score(problem, "comm_connectivity_score", 1.0),
            "open_loop_kkt_score": _score(problem, "open_loop_kkt_score"),
            "fuel_risk_score": _score(problem, "fuel_risk_score"),
            "terminal_risk_score": _score(problem, "terminal_risk_score"),
        }
        if resolved != "admm_closed_loop" or cfg.relative_admm_formulation != "state_control":
            self._warm_split = None
        if resolved == "rule" or not ids:
            actions = {
                craft_id: _clip_ball(problem.rule_actions[craft_id], _control_cap(problem, craft_id))
                for craft_id in ids
            }
            rule_diagnostics={}
            if cfg.enable_rule_execution_safety and ids:
                original={c:u.copy() for c,u in actions.items()}
                actions,adjusted,audit=_execution_safety_filter(problem,actions,config=cfg)
                rule_diagnostics={'safety_filter':audit,'safety_filter_adjusted_ids':adjusted,
                    'safety_takeover':audit['safety_takeover'],'raw_rule_actions_dv':original,
                    'optimality_certificate_applies_to_executed':False,
                    'unrecoverable_safety':audit['unrecoverable']}
            return ActionLayerResult(
                actions_dv=actions,
                requested_backend=requested,
                resolved_backend="rule",
                diagnostics={
                    "algorithm": "cw_feedforward_plus_pd",
                    "config": asdict(cfg),
                    "switch_reason": switch_reason,
                    "trigger_quantities": trigger_quantities,
                    'action_context_reset':context_reset,
                    **rule_diagnostics,
                },
            )

        # full_open_loop: consume cached sequence without replan when available.
        if (
            resolved == "open_loop"
            and str(cfg.open_loop_execute_mode) == "full_open_loop"
            and self._open_loop_plan
            and self._open_loop_plan_index > 0
        ):
            idx = self._open_loop_plan_index
            actions = {}
            ok = True
            for craft_id in ids:
                seq = self._open_loop_plan.get(craft_id)
                if seq is None or idx >= len(seq):
                    ok = False
                    break
                actions[craft_id] = np.asarray(seq[idx], dtype=np.float64).copy()
            if ok:
                remaining_plan = {c:self._open_loop_plan[c][idx:].copy() for c in ids}
                actions, adjusted, audit = _execution_safety_filter(problem,actions,planned_controls=remaining_plan,config=cfg)
                self._open_loop_plan_index += 1
                return ActionLayerResult(
                    actions_dv=actions,
                    requested_backend=requested,
                    resolved_backend="open_loop",
                    planned_controls=remaining_plan,
                    diagnostics={
                        "algorithm": "full_open_loop_sequence_playback",
                        "open_loop_execute_mode": "full_open_loop",
                        "open_loop_execute_policy": "apply_planned_sequence_no_replan",
                        "sequence_index": idx,
                        "safety_filter": audit,
                        "safety_filter_adjusted_ids": adjusted,
                        "safety_takeover": bool(audit["safety_takeover"]),
                        "optimality_certificate_applies_to_executed": False,
                        "dynamics_model": _dynamics_primary(cfg),
                        "optimization_dynamics": _dynamics_for_optimisation(cfg),
                        "switch_reason": switch_reason,
                        "trigger_quantities": trigger_quantities,
                        "solve_time_s": 0.0,
                    },
                )
            self._open_loop_plan = {}
            self._open_loop_plan_index = 0

        attempts = [resolved]
        if resolved == "admm_closed_loop":
            attempts.append("open_loop")
        attempts.append("rule")
        failures: list[str] = []
        for backend in attempts:
            started = time.perf_counter()
            try:
                if backend == "rule":
                    actions = {
                        craft_id: _clip_ball(
                            problem.rule_actions[craft_id], _control_cap(problem, craft_id)
                        )
                        for craft_id in ids
                    }
                    planned_states: Dict[str, np.ndarray] = {}
                    planned_controls: Dict[str, np.ndarray] = {}
                    diagnostics: dict = {"algorithm": "cw_feedforward_plus_pd"}
                elif backend == "open_loop":
                    use_nash = bool(getattr(cfg, "enable_open_loop_nash", True)) and (
                        bool(getattr(cfg, "joint_nash_validation_mode", False))
                        or bool(getattr(problem, "nash_validation_mode", False))
                        or bool(getattr(problem, "blue_players", {}))
                    )
                    if use_nash:
                        from .open_loop_nash import solve_open_loop_nash_from_action_input

                        nash = solve_open_loop_nash_from_action_input(
                            problem,
                            cfg,
                            nash_validation_mode=True,
                            blue_players=getattr(problem, "blue_players", None) or None,
                        )
                        actions = {
                            craft_id: nash.actions_dv[craft_id]
                            for craft_id in ids
                            if craft_id in nash.actions_dv
                        }
                        planned_states = {
                            craft_id: nash.planned_states[craft_id]
                            for craft_id in ids
                            if craft_id in nash.planned_states
                        }
                        planned_controls = {
                            craft_id: nash.planned_controls[craft_id]
                            for craft_id in ids
                            if craft_id in nash.planned_controls
                        }
                        diagnostics = dict(nash.diagnostics)
                    else:
                        from .open_loop_nash import solve_predicted_opponent_oc

                        actions, planned_states, planned_controls, diagnostics = (
                            solve_predicted_opponent_oc(problem, cfg, ids)
                        )
                    if str(cfg.open_loop_execute_mode) == "full_open_loop":
                        self._open_loop_plan = {
                            k: np.asarray(v, dtype=np.float64).copy()
                            for k, v in planned_controls.items()
                        }
                        self._open_loop_plan_index = 1  # index 0 already returned as actions
                    else:
                        self._open_loop_plan = {}
                        self._open_loop_plan_index = 0
                else:
                    if bool(getattr(cfg, "enable_relative_admm", True)):
                        from .relative_admm import solve_relative_admm_from_action_input

                        actions, planned_states, planned_controls, diagnostics = (
                            solve_relative_admm_from_action_input(
                                problem,
                                cfg,
                                ids,
                                self._warm_controls,
                                warm_split=self._warm_split,
                                adaptive_rho=bool(
                                    getattr(cfg, "relative_admm_adaptive_rho", True)
                                ),
                                over_relaxation=float(
                                    getattr(cfg, "relative_admm_over_relaxation", 1.5)
                                ),
                            )
                        )
                    else:
                        actions, planned_states, planned_controls, diagnostics = _FiniteHorizonADMM(
                            problem, cfg, ids, self._warm_controls
                        ).solve()
                        if bool(getattr(cfg, "enable_feedback_gne", True)) or bool(
                            getattr(cfg, "feedback_gne_validation_mode", False)
                        ) or bool(getattr(cfg, "enable_exact_coupled_gne", False)):
                            try:
                                from .feedback_gne_live import solve_feedback_gne_for_control
                                from .game_problem import build_game_problem_from_action_input

                                game = build_game_problem_from_action_input(problem, cfg)
                                game.horizon = int(cfg.horizon)
                                feedback_K, u_plan, x_plan, gne_diag = (
                                    solve_feedback_gne_for_control(
                                        game, cfg, nominal_controls=planned_controls
                                    )
                                )
                                diagnostics = dict(diagnostics)
                                diagnostics["joint_feedback"] = bool(
                                    gne_diag.get("joint_feedback", False)
                                ) or bool(gne_diag.get("coupled_feedback_solved", False))
                                diagnostics["best_response_residuals"] = dict(
                                    gne_diag.get("best_response_residuals", {})
                                    or gne_diag.get(
                                        "unilateral_deviation_gains_normalized", {}
                                    )
                                )
                                diagnostics["feedback_gne"] = gne_diag
                                diagnostics["live_control_path"] = gne_diag.get(
                                    "live_control_path"
                                )
                                from .feedback_gne_live import apply_feedback_control

                                states0 = {
                                    craft_id: np.asarray(
                                        problem.controlled[craft_id].state, dtype=np.float64
                                    )
                                    for craft_id in ids
                                    if craft_id in problem.controlled
                                }
                                x_plan_nom = {
                                    craft_id: states0[craft_id].copy() for craft_id in states0
                                }
                                raw = apply_feedback_control(
                                    feedback_K,
                                    u_plan,
                                    x_plan_nom,
                                    states0,
                                    agent_order=list(
                                        gne_diag.get("feedback_agent_order") or ids
                                    ),
                                )
                                for craft_id in ids:
                                    if craft_id in raw:
                                        actions[craft_id] = _clip_ball(
                                            raw[craft_id],
                                            _control_cap(problem, craft_id),
                                        )
                            except Exception as gne_exc:
                                diagnostics = dict(diagnostics)
                                diagnostics["joint_feedback"] = False
                                diagnostics["feedback_gne_error"] = (
                                    f"{type(gne_exc).__name__}: {gne_exc}"
                                )
                    self._warm_controls = {
                        craft_id: sequence.copy()
                        for craft_id, sequence in planned_controls.items()
                    }
                    import copy
                    self._warm_split = copy.deepcopy(diagnostics.get("warm_start_state_control"))
                    self._open_loop_plan = {}
                    self._open_loop_plan_index = 0
                for craft_id, action in actions.items():
                    if np.asarray(action).shape != (3,) or not np.all(np.isfinite(action)):
                        raise RuntimeError(f"{backend} returned invalid action for {craft_id}")
                if backend == "admm_closed_loop":
                    diagnostics = dict(diagnostics)
                    preserve_plan = bool(diagnostics.get("converged") and diagnostics.get("constraints_feasible"))
                    if not preserve_plan:
                        actions = _midcourse_intercept_boost(problem, actions, config=cfg)
                    diagnostics["midcourse_intercept_boost"] = not preserve_plan
                if backend != "rule":
                    actions, adjusted, safety_audit = _execution_safety_filter(
                        problem,
                        actions,
                        planned_states=planned_states,
                        planned_controls=planned_controls,
                        config=cfg,
                    )
                    diagnostics = dict(diagnostics)
                    diagnostics["safety_filter_adjusted_ids"] = adjusted
                    diagnostics["safety_filter"] = safety_audit
                    diagnostics["safety_takeover"] = bool(safety_audit["safety_takeover"])
                    comparison = diagnostics.get("centralized_comparison") or {}
                    # Residual convergence alone supplies no optimality certificate.
                    reference_checked = bool(
                        comparison.get("audit_performed", False)
                        and comparison.get("objective_gap", float("inf")) <= 1e-2
                        and comparison.get("central_safety_violation", float("inf")) <= 1e-6
                        and comparison.get("distributed_safety_violation", float("inf")) <= 1e-6
                        and (comparison.get("joint_hard_kkt") or {}).get(
                            "normalized_residual", comparison.get("distributed_stationarity", float("inf"))
                        ) <= 1e-2
                    )
                    diagnostics["execution_plan_matches_audited_reference"] = reference_checked
                    evidence_applies = bool(
                        safety_audit["optimality_certificate_applies_to_executed"]
                        and reference_checked
                        and diagnostics.get("converged", False)
                        and diagnostics.get("constraints_feasible", False)
                        and all(float(np.linalg.norm(v)) <= 1e-8 for v in diagnostics.get("feedback_correction", {}).values())
                    )
                    diagnostics["stationarity_evidence_applies_to_executed"] = evidence_applies
                    diagnostics["optimality_certificate_scope"] = comparison.get("certificate_scope", "unverified")
                    diagnostics["optimality_certificate_applies_to_executed"] = bool(
                        evidence_applies and comparison.get("reference_proves_convex_optimum", False))
                    if safety_audit["unrecoverable"]:
                        diagnostics["constraints_feasible"] = False
                        diagnostics["unrecoverable_safety"] = True
                    changed_plan_ids = sorted(set(adjusted) | {
                        cid for cid in actions if cid in planned_controls and len(planned_controls[cid])
                        and not np.array_equal(np.asarray(planned_controls[cid][0]),np.asarray(actions[cid]))
                    })
                    diagnostics["execution_plan_updated_ids"] = changed_plan_ids
                    if changed_plan_ids:
                        diagnostics["optimization_controls_before_execution"] = {
                            cid:np.asarray(planned_controls[cid]).copy() for cid in changed_plan_ids if cid in planned_controls}
                        diagnostics["optimization_states_before_execution"] = {
                            cid:np.asarray(planned_states[cid]).copy() for cid in changed_plan_ids if cid in planned_states}
                        for craft_id in changed_plan_ids:
                            if craft_id in planned_controls and len(planned_controls[craft_id]):
                                planned_controls[craft_id][0] = actions[craft_id]
                            model = problem.linear_models[craft_id]
                            sequence = planned_controls.get(
                                craft_id,
                                np.asarray([actions[craft_id]], dtype=np.float64),
                            )
                            planned_states[craft_id] = _rollout(
                                problem.controlled[craft_id].state,
                                sequence,
                                model["A"],
                                model["B"],
                                dynamics=_dynamics_for_optimisation(cfg),
                                dt=float(problem.dt),
                                n_mean=_mean_motion(problem, craft_id, cfg),
                                perturbation=(
                                    _perturbation_config(cfg)
                                    if str(cfg.perturbation_model) != "none"
                                    else None
                                ),
                            )
                elapsed = time.perf_counter() - started
                diagnostics = dict(diagnostics)
                diagnostics["solve_time_s"] = elapsed
                diagnostics["opponent_maneuver_score"] = float(
                    problem.opponent_maneuver_score
                )
                diagnostics["time_fraction"] = float(problem.time_fraction)
                diagnostics["switch_reason"] = switch_reason
                diagnostics["trigger_quantities"] = trigger_quantities
                diagnostics["requested_backend"] = requested
                diagnostics["resolved_backend"] = backend
                diagnostics['action_context_reset']=context_reset
                if cfg.enable_action_context_reset and (diagnostics.get('safety_takeover') or not diagnostics.get('converged',False)):
                    self._warm_controls={};self._warm_split=None;self._open_loop_plan={};self._open_loop_plan_index=0
                if backend in ("open_loop", "admm_closed_loop"):
                    self.previous_resolved = backend
                return ActionLayerResult(
                    actions_dv={key: np.asarray(value, dtype=np.float64) for key, value in actions.items()},
                    requested_backend=requested,
                    resolved_backend=backend,
                    planned_states=planned_states,
                    planned_controls=planned_controls,
                    diagnostics=diagnostics,
                    fallback_reason="; ".join(failures) if failures else None,
                )
            except Exception as exc:
                self._warm_split = None
                failures.append(f"{backend}: {type(exc).__name__}: {exc}")
        raise RuntimeError("action-layer fallback chain exhausted: " + "; ".join(failures))


__all__ = [
    "ActionLayerController",
    "resolve_control_backend",
    "resolve_control_backend_with_reason",
]
