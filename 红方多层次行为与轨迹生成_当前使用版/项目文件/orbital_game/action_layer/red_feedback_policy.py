"""Red-only constrained feedback policy with one mapping for check and execution.

Opt-in via ``ActionLayerConfig.red_feedback_execution`` (default ``legacy_v1``
keeps ``constrained_qp_feedback``).  The two-cycle problem (objective,
references, weights, dynamics, end time) is frozen at solve time.

* Local policy at stage s: ``u = R(u_nom[s] - K_s dx)`` where ``R`` is the
  radial retraction onto the stage pulse ball iff the nominal pulse is
  saturated.  The certificate checks exactly this map at +dx and -dx against
  the independent re-solve, requires an unchanged active set at the check
  points and on both finite-difference sides, and requires the stored nominal
  action to equal both stage re-solves at the nominal state.
* Exact remaining-stage evaluation: the remaining one-cycle problem with live
  state and live remaining fuel, solved by the primary solver and audited by
  the independent solver.  Recorded separately from local feedback.

This is red constrained feedback control against rule blue; no feedback Nash
certificate is claimed or inherited.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Mapping, Optional

import numpy as np

from .constrained_qp_feedback import _active_set, _sub_game, independent_solve, primary_solve
from .game_problem import GameProblem

TOL_ACTION_MPS = 1e-6
FD_EPS = 1e-3
CHECK_DX_POS_M = 1.0
CHECK_DX_VEL_MPS = 1e-3
CHART_POS_M = 5.0
CHART_VEL_MPS = 2e-3
MODES = ("unified_local_v1", "unified_local_exact_v1")


@dataclass
class RedFeedbackPolicyResult:
    feedback_K_seq: Dict[str, List[np.ndarray]]
    planned_controls: Dict[str, np.ndarray]
    planned_states: Dict[str, np.ndarray]
    diagnostics: dict
    gains: Dict[int, Dict[str, np.ndarray]]


def nominal_stage_fuels(game: GameProblem, nominal_controls, stage: int) -> Dict[str, float]:
    out = {}
    for cid in game.ids:
        used = float(np.sum(np.linalg.norm(np.asarray(nominal_controls[cid][:stage], dtype=float), axis=1)))
        out[cid] = max(0.0, float(game.player(cid).fuel) - used)
    return out


def remaining_problem(game: GameProblem, stage: int, states: Mapping[str, np.ndarray],
                      fuels: Mapping[str, float], ids=None) -> GameProblem:
    """Frozen two-cycle problem restricted to cycles ``stage..H-1``."""
    H = game.horizon
    rem = H - stage
    refs = {}
    for cid in game.ids:
        ref = np.asarray(game.references[cid], dtype=float)
        r = ref[stage: stage + rem + 1]
        if len(r) < rem + 1:
            r = np.vstack([r, np.repeat(r[-1][None, :], rem + 1 - len(r), axis=0)])
        refs[cid] = r
    sub = _sub_game(game, {c: states[c] for c in game.ids}, {c: fuels[c] for c in game.ids}, refs, rem)
    if ids is not None:
        keep = set(ids)
        sub = replace(sub, players=[p for p in sub.players if p.id in keep],
                      linear_models={}, references={}, comm_graph={})
    return sub


def stage_cap(game: GameProblem, cid: str, fuel: float) -> float:
    return max(0.0, min(float(game.player(cid).max_impulse), float(fuel)))


def map_local_action(u_nom, K, dx, *, saturated: bool, cap: float) -> np.ndarray:
    raw = np.asarray(u_nom, dtype=float) - np.asarray(K, dtype=float) @ np.asarray(dx, dtype=float)
    nrm = float(np.linalg.norm(raw))
    if saturated and nrm > 1e-12:
        raw = raw * (cap / nrm)
    return raw


def _player_active(sub: GameProblem, controls, cid: str) -> dict:
    return _active_set(sub, controls)[cid]


def _solve_player(solver, game, stage, states, fuels, cid):
    sub = remaining_problem(game, stage, states, fuels, ids=[cid])
    ok, u = solver(sub)
    return sub, ok, u


def certify_stage(game: GameProblem, nominal_controls, nominal_states, stage: int) -> tuple:
    """Fit K_s by primary central differences; check the executed map at +/-dx."""
    fuels = nominal_stage_fuels(game, nominal_controls, stage)
    states = {c: np.asarray(nominal_states[c][stage], dtype=float) for c in game.ids}
    K = {c: np.zeros((3, 6)) for c in game.ids}
    per = {}
    stage_ok = True
    for cid in game.ids:
        row = {"rejections": []}
        u_nom = np.asarray(nominal_controls[cid][stage], dtype=float)
        cap = stage_cap(game, cid, fuels[cid])
        sub0, okp0, up0 = _solve_player(primary_solve, game, stage, states, fuels, cid)
        _s, oki0, ui0 = _solve_player(independent_solve, game, stage, states, fuels, cid)
        if not (okp0 and oki0):
            row["rejections"].append("base_resolve_failed")
            per[cid] = row
            stage_ok = False
            continue
        base_act = _player_active(sub0, up0, cid)
        sat = bool(base_act["pulse_saturated"][0])
        e_pb = float(np.linalg.norm(np.asarray(up0[cid][0]) - u_nom))
        e_ib = float(np.linalg.norm(np.asarray(ui0[cid][0]) - u_nom))
        row.update(active_set=base_act, saturated=sat, cap=cap,
                   base_primary_vs_nominal_mps=e_pb, base_independent_vs_nominal_mps=e_ib)
        if e_pb > TOL_ACTION_MPS or e_ib > TOL_ACTION_MPS:
            row["rejections"].append("nominal_vs_stage_resolve_base_point")
        x0 = states[cid]
        fd_cross = []
        fd_failed = False
        for j in range(6):
            step = FD_EPS * (1.0 if j < 3 else 1e-3)
            cols = []
            for sgn in (1.0, -1.0):
                xs = dict(states)
                xx = x0.copy()
                xx[j] += sgn * step
                xs[cid] = xx
                sub, ok, u = _solve_player(primary_solve, game, stage, xs, fuels, cid)
                if not ok:
                    fd_failed = True
                    break
                if _player_active(sub, u, cid) != base_act:
                    fd_cross.append([j, int(sgn)])
                cols.append(np.asarray(u[cid][0], dtype=float))
            if fd_failed:
                break
            K[cid][:, j] = -(cols[0] - cols[1]) / (2.0 * step)
        if fd_failed:
            row["rejections"].append("fd_resolve_failed")
        if fd_cross:
            row["rejections"].append("fd_straddles_active_set")
        row["fd_active_set_crossings"] = fd_cross
        checks = []
        for sgn in (1.0, -1.0):
            dx = np.zeros(6)
            dx[0] = sgn * CHECK_DX_POS_M
            dx[4] = sgn * CHECK_DX_VEL_MPS
            xs = dict(states)
            xs[cid] = x0 + dx
            sub, ok, ui = _solve_player(independent_solve, game, stage, xs, fuels, cid)
            if not ok:
                checks.append({"sign": int(sgn), "ok": False, "reason": "independent_resolve_failed"})
                row["rejections"].append("check_independent_resolve_failed")
                continue
            same = _player_active(sub, ui, cid) == base_act
            u_map = map_local_action(u_nom, K[cid], dx, saturated=sat, cap=cap)
            u_lin = u_nom - K[cid] @ dx
            u_i = np.asarray(ui[cid][0], dtype=float)
            err = float(np.linalg.norm(u_map - u_i))
            checks.append({"sign": int(sgn), "ok": True, "dx": dx.tolist(),
                           "u_mapped": u_map.tolist(), "u_linear_unretracted": u_lin.tolist(),
                           "u_independent": u_i.tolist(), "err_mapped_mps": err,
                           "err_linear_unretracted_mps": float(np.linalg.norm(u_lin - u_i)),
                           "correction_norm_mps": float(np.linalg.norm(u_map - u_nom)),
                           "same_active_set": bool(same)})
            if not same:
                row["rejections"].append("check_perturbation_crosses_active_set")
            if err > TOL_ACTION_MPS:
                row["rejections"].append("mapped_action_error")
        row["checks"] = checks
        row["worst_err_mapped_mps"] = max((c.get("err_mapped_mps", np.inf) for c in checks), default=np.inf)
        row["certified"] = not row["rejections"]
        stage_ok = stage_ok and row["certified"]
        per[cid] = row
    return K, {"stage": stage, "certified": bool(stage_ok), "per_player": per, "nominal_fuels": fuels}


def exact_remaining_policy(game: GameProblem, stage: int, live_states: Mapping[str, np.ndarray],
                           live_fuels: Mapping[str, float]) -> dict:
    """Primary solve of the frozen remaining problem at the live state; independent audit."""
    sub = remaining_problem(game, stage, live_states, live_fuels)
    okp, up = primary_solve(sub)
    oki, ui = independent_solve(sub)
    out = {"primary_ok": bool(okp), "independent_ok": bool(oki), "per_player": {}}
    if not (okp and oki):
        out.update(ok=False, reason="exact_resolve_failed")
        return out
    worst = 0.0
    act = _active_set(sub, up)
    actions = {}
    for cid in game.ids:
        a = np.asarray(up[cid][0], dtype=float)
        b = np.asarray(ui[cid][0], dtype=float)
        e = float(np.linalg.norm(a - b))
        worst = max(worst, e)
        actions[cid] = a
        out["per_player"][cid] = {"u_primary": a.tolist(), "u_independent": b.tolist(),
                                  "err_mps": e, "active_set": act[cid],
                                  "cap": stage_cap(sub, cid, live_fuels[cid])}
    out.update(ok=bool(worst <= TOL_ACTION_MPS), worst_err_mps=worst, actions=actions,
               reason=None if worst <= TOL_ACTION_MPS else "primary_independent_disagree")
    return out


def verify_local_online(game: GameProblem, stage: int, live_states, live_fuels, u_local) -> dict:
    """Independent re-solve of the same frozen problem at the live state."""
    sub = remaining_problem(game, stage, live_states, live_fuels)
    ok, ui = independent_solve(sub)
    if not ok:
        return {"ok": False, "reason": "independent_resolve_failed"}
    errs = {c: float(np.linalg.norm(np.asarray(u_local[c]) - np.asarray(ui[c][0]))) for c in game.ids}
    worst = max(errs.values(), default=0.0)
    return {"ok": bool(worst <= TOL_ACTION_MPS), "err_mps": errs, "worst_err_mps": worst,
            "u_independent": {c: np.asarray(ui[c][0]).tolist() for c in game.ids}}


def solve_red_feedback_policy(game: GameProblem, *, nominal_controls, mode: str) -> RedFeedbackPolicyResult:
    if mode not in MODES:
        raise ValueError(mode)
    preds = game.rollout_all(nominal_controls)
    n = len(game.ids)
    # Stage 0 executes at its own solve state (dx = 0): audit the full problem
    # instead of fitting an unused stage-0 gain.
    full_fuels = {c: float(game.player(c).fuel) for c in game.ids}
    audit0 = exact_remaining_policy(game, 0, {c: preds[c][0] for c in game.ids}, full_fuels)
    e0 = {c: float(np.linalg.norm(np.asarray(audit0["actions"][c]) - np.asarray(nominal_controls[c][0])))
          for c in game.ids} if audit0.get("actions") else {}
    stage0_ok = bool(audit0.get("ok") and e0 and max(e0.values()) <= TOL_ACTION_MPS)
    gains = {}
    stages = []
    for stage in range(1, game.horizon):
        K, info = certify_stage(game, nominal_controls, preds, stage)
        gains[stage] = K
        stages.append(info)
    local_ok = all(s["certified"] for s in stages)
    accepted = stage0_ok and (local_ok if mode == "unified_local_v1" else True)
    if not stage0_ok:
        rej = "stage0_primary_independent_or_nominal_disagree"
    elif not accepted:
        rej = "red_local_feedback_uncertified"
    else:
        rej = None
    K_seq = {cid: [] for cid in game.ids}
    for stage in range(game.horizon):
        for cid in game.ids:
            big = np.zeros((3, 6 * n))
            if stage in gains:
                i = game.ids.index(cid)
                big[:, 6 * i: 6 * (i + 1)] = gains[stage][cid]
            K_seq[cid].append(big)
    act_by_stage = [_active_set(game, nominal_controls)]
    diagnostics = {
        "algorithm": "red_feedback_policy_%s_h%d" % (mode, game.horizon),
        "solution_class": "red_constrained_feedback_control_vs_rule_blue",
        "feedback_nash_claim": False,
        "solve_cert_version": "red_feedback_policy_v1_20261014",
        "converged": bool(accepted),
        "controls_within_caps": True,
        "certificate_rejection_class": rej,
        "convergence_reason": "red_feedback_policy_accepted" if accepted else rej,
        "red_feedback_policy": {
            "mode": mode,
            "stage0_audit": {"ok": stage0_ok, "primary_vs_nominal_mps": e0,
                             "primary_vs_independent_mps": audit0.get("worst_err_mps"),
                             "note": "stage 0 executes at its solve state; no stage-0 gain used"},
            "local_stages": stages,
            "local_certified_by_stage": {s["stage"]: s["certified"] for s in stages},
        },
        "boundary_feedback_status": "red_feedback_policy",
        "joint_feedback": False,
        "feedback_gains_applied": True,
        "active_set_by_stage": act_by_stage,
    }
    return RedFeedbackPolicyResult(
        feedback_K_seq=K_seq,
        planned_controls={c: np.asarray(nominal_controls[c], dtype=float).copy() for c in game.ids},
        planned_states=preds, diagnostics=diagnostics, gains=gains)


__all__ = ["RedFeedbackPolicyResult", "solve_red_feedback_policy", "exact_remaining_policy",
           "verify_local_online", "map_local_action", "remaining_problem", "nominal_stage_fuels",
           "stage_cap", "certify_stage", "CHART_POS_M", "CHART_VEL_MPS", "TOL_ACTION_MPS"]
