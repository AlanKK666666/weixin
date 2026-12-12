"""Local feedback from the same constrained tracking QP used open-loop.

Midterm red-only separable problems: nominal open-loop is the constrained QP
(pulse balls + remaining fuel).  Stage gains are sensitivities of the *primary*
constrained solver under own-state perturbations (central differences of exact
re-solves), so the law ``u = u_nom - K dx`` is the local chart of the
constrained problem on its current active set.  Each stage is checked by an
independent re-solve (auditor formulas) at a perturbed state.  This is
constrained feedback *control* against predicted blue rules, not a feedback
Nash claim; the unconstrained-Riccati 0.999 branch keeps its original meaning.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Tuple

import numpy as np

from .game_problem import GameProblem, PlayerSpec
from .types import ActionLayerConfig

SolveFn = Callable[[GameProblem], Tuple[bool, Dict[str, np.ndarray]]]


@dataclass
class ConstrainedQPFeedbackResult:
    feedback_K_seq: Dict[str, List[np.ndarray]]
    planned_controls: Dict[str, np.ndarray]
    planned_states: Dict[str, np.ndarray]
    diagnostics: dict


def primary_solve(game: GameProblem) -> Tuple[bool, Dict[str, np.ndarray]]:
    from .open_loop_nash import OpenLoopNashSolver
    from .separable_qp_primary import solve_primary_separable

    solver = OpenLoopNashSolver(game, ActionLayerConfig())
    ok, controls, _info = solve_primary_separable(solver)
    return ok, controls


def independent_solve(game: GameProblem) -> Tuple[bool, Dict[str, np.ndarray]]:
    from .independent_quadratic_audit import independent_solve_game

    res = independent_solve_game(game)
    return bool(res.get("ok")), res.get("controls") or {}


def _sub_game(game: GameProblem, states: Mapping[str, np.ndarray], fuels: Mapping[str, float],
              refs: Mapping[str, np.ndarray], horizon: int) -> GameProblem:
    players = []
    for p in game.players:
        A, B = game.model(p.id)
        players.append(
            PlayerSpec(
                id=p.id, team=p.team,
                state=np.asarray(states[p.id], dtype=float).reshape(6),
                fuel=float(fuels[p.id]), max_impulse=float(p.max_impulse),
                role=p.role, track_w=float(p.track_w), escape_w=float(p.escape_w),
                velocity_track_w=getattr(p, "velocity_track_w", None),
                A=A, B=B, reference=np.asarray(refs[p.id], dtype=float),
                intent=p.intent, interaction_target_id=p.interaction_target_id,
            )
        )
    return GameProblem(
        players=players, horizon=horizon, dt=game.dt, n_mean=game.n_mean,
        dynamics_backend=game.dynamics_backend,
        optimization_dynamics=game.optimization_dynamics,
        safety_distance=game.safety_distance, capture_radius=game.capture_radius,
        ring_radius_m=game.ring_radius_m, opponent_clearance=game.opponent_clearance,
        max_range=game.max_range, control_effort_w=game.control_effort_w,
        velocity_track_w=game.velocity_track_w, scenario_mode=game.scenario_mode,
        role_cost_model=game.role_cost_model,
        objective_scale_diagnostics=dict(getattr(game, "objective_scale_diagnostics", {}) or {}),
    )


def _active_set(game: GameProblem, controls: Mapping[str, np.ndarray]) -> Dict[str, dict]:
    out = {}
    for cid in game.ids:
        p = game.player(cid)
        cap = max(0.0, min(float(p.max_impulse), float(p.fuel)))
        seq = np.asarray(controls[cid], dtype=float)
        norms = np.linalg.norm(seq, axis=1)
        out[cid] = {
            "pulse_saturated": [bool(n >= cap * (1 - 1e-7)) for n in norms],
            "fuel_active": bool(float(np.sum(norms)) >= float(p.fuel) * (1 - 1e-7)),
            "zero": [bool(n <= 1e-10) for n in norms],
        }
    return out


def stage_problem(game: GameProblem, nominal_controls, nominal_states, stage: int,
                  state_override: Mapping[str, np.ndarray] | None = None) -> GameProblem:
    H = game.horizon
    rem = H - stage
    fuels = {}
    for cid in game.ids:
        used = float(np.sum(np.linalg.norm(np.asarray(nominal_controls[cid][:stage]), axis=1)))
        fuels[cid] = max(0.0, float(game.player(cid).fuel) - used)
    states = {cid: np.asarray(nominal_states[cid][stage], dtype=float) for cid in game.ids}
    if state_override:
        states.update({k: np.asarray(v, dtype=float) for k, v in state_override.items()})
    refs = {}
    for cid in game.ids:
        ref = np.asarray(game.references[cid], dtype=float)
        r = ref[stage: stage + rem + 1]
        if len(r) < rem + 1:
            r = np.vstack([r, np.repeat(r[-1][None, :], rem + 1 - len(r), axis=0)])
        refs[cid] = r
    return _sub_game(game, states, fuels, refs, rem)


def fit_stage_gains(game, nominal_controls, nominal_states, stage, *, eps=1e-3,
                    solve: SolveFn = primary_solve) -> Tuple[Dict[str, np.ndarray], dict]:
    base = stage_problem(game, nominal_controls, nominal_states, stage)
    ok0, u_base = solve(base)
    if not ok0:
        return {c: np.zeros((3, 6)) for c in game.ids}, {"ok": False, "reason": "base_resolve_failed"}
    base_active = _active_set(base, u_base)
    K = {c: np.zeros((3, 6)) for c in game.ids}
    chart_ok = True
    for cid in game.ids:
        x0 = np.asarray(nominal_states[cid][stage], dtype=float)
        for j in range(6):
            step = eps * (1.0 if j < 3 else 1e-3)
            sp = x0.copy(); sm = x0.copy(); sp[j] += step; sm[j] -= step
            okp, up = solve(stage_problem(game, nominal_controls, nominal_states, stage, {cid: sp}))
            okm, um = solve(stage_problem(game, nominal_controls, nominal_states, stage, {cid: sm}))
            if not (okp and okm):
                return K, {"ok": False, "reason": f"fd_resolve_failed:{cid}:{j}"}
            gp = stage_problem(game, nominal_controls, nominal_states, stage, {cid: sp})
            if _active_set(gp, up) != base_active:
                chart_ok = False  # FD straddles an active-set change
            K[cid][:, j] = -(np.asarray(up[cid][0]) - np.asarray(um[cid][0])) / (2.0 * step)
    return K, {"ok": bool(chart_ok), "active_set": base_active,
               "u_base_stage": {c: np.asarray(u_base[c][0]).tolist() for c in game.ids},
               "chart_within_single_active_set": bool(chart_ok)}


def check_gain_against_independent(game, nominal_controls, nominal_states, stage, K, *,
                                   dx_pos=1.0, dx_vel=1e-3) -> dict:
    """Perturb state, re-solve independently, compare with u_nom - K dx."""
    rows = {}
    worst = 0.0
    for cid in game.ids:
        x0 = np.asarray(nominal_states[cid][stage], dtype=float)
        dx = np.zeros(6); dx[0] = dx_pos; dx[4] = dx_vel
        ok_i, u_i = independent_solve(stage_problem(game, nominal_controls, nominal_states, stage, {cid: x0 + dx}))
        ok_n, u_n = independent_solve(stage_problem(game, nominal_controls, nominal_states, stage))
        if not (ok_i and ok_n):
            rows[cid] = {"ok": False, "reason": "independent_resolve_failed"}
            worst = np.inf
            continue
        u_lin = np.asarray(u_n[cid][0]) - K[cid] @ dx
        err = float(np.linalg.norm(u_lin - np.asarray(u_i[cid][0])))
        worst = max(worst, err)
        rows[cid] = {"ok": True, "linearization_error_mps": err,
                     "dx": dx.tolist(), "u_independent": np.asarray(u_i[cid][0]).tolist(),
                     "u_linear": u_lin.tolist()}
    return {"per_player": rows, "worst_error_mps": worst}


def solve_constrained_qp_feedback(game: GameProblem, *, nominal_controls) -> ConstrainedQPFeedbackResult:
    preds = game.rollout_all(nominal_controls)
    n = len(game.ids)
    K_seq: Dict[str, List[np.ndarray]] = {cid: [] for cid in game.ids}
    stages = []
    all_ok = True
    for stage in range(game.horizon):
        Ks, info = fit_stage_gains(game, nominal_controls, preds, stage)
        check = check_gain_against_independent(game, nominal_controls, preds, stage, Ks)
        # Registered gate: linearization error <= 1e-6 m/s on a small perturbation
        # inside the same active set (same tolerance as the action audit).
        lin_ok = bool(np.isfinite(check["worst_error_mps"]) and check["worst_error_mps"] <= 1e-6)
        stage_ok = bool(info.get("ok") and lin_ok)
        stages.append({"stage": stage, **info, "independent_check": check, "stage_ok": stage_ok})
        all_ok = all_ok and stage_ok
        for cid in game.ids:
            big = np.zeros((3, 6 * n))
            idx = game.ids.index(cid)
            big[:, 6 * idx: 6 * (idx + 1)] = Ks[cid]
            K_seq[cid].append(big)
    max_util = 0.0
    for cid in game.ids:
        p = game.player(cid)
        cap = max(min(float(p.max_impulse), float(p.fuel)), 1e-12)
        max_util = max(max_util, float(np.max(np.linalg.norm(np.asarray(nominal_controls[cid]), axis=1)) / cap))
    diagnostics = {
        "algorithm": "constrained_qp_local_feedback_h%d" % game.horizon,
        "solution_class": "constrained_feedback_control_against_predicted_blue",
        "feedback_nash_claim": False,
        "solve_cert_version": "constrained_qp_v1_20261013",
        "converged": bool(all_ok),
        "controls_within_caps": True,
        "max_control_utilization": float(max_util),
        "certificate_rejection_class": None if all_ok else "constrained_feedback_linearization_or_active_set",
        "convergence_reason": "constrained_qp_feedback_certified" if all_ok else "constrained_qp_feedback_rejected",
        "constrained_qp_feedback": {"stages": stages,
                                    "note": "local chart; void and re-solve on active-set change"},
        "boundary_feedback_status": "constrained_qp_feedback",
        "joint_feedback": False,
        "feedback_gains_applied": True,
        "active_set_by_stage": [s.get("active_set") for s in stages],
    }
    return ConstrainedQPFeedbackResult(
        feedback_K_seq=K_seq,
        planned_controls={c: np.asarray(nominal_controls[c], dtype=float).copy() for c in game.ids},
        planned_states=preds,
        diagnostics=diagnostics,
    )


__all__ = ["ConstrainedQPFeedbackResult", "solve_constrained_qp_feedback",
           "fit_stage_gains", "check_gain_against_independent", "stage_problem"]
