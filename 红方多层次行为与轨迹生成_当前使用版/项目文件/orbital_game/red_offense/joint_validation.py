"""Opt-in joint red/blue execution for the three specified sub-scenes.

The business runner still supplies blue rule commands as a baseline.  This
adapter replaces them with controls from the same game solved for all players.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Mapping

import numpy as np

from ..action_layer.controller import _execution_safety_filter
from ..action_layer.feedback_gne_live import apply_feedback_control
from ..action_layer.feedback_gne_coupled import CoupledFeedbackNashSolver
from ..action_layer.game_problem import build_game_problem_from_action_input
from ..action_layer.open_loop_nash import OpenLoopNashSolver
from ..action_layer.types import ActionLayerConfig, ActionLayerInput, ActionLayerResult


def solve_joint_action(
    problem: ActionLayerInput,
    config: ActionLayerConfig,
    backend: str,
    blue_rule_actions: Mapping[str, np.ndarray],
    *,
    midterm_pulse_only: bool = False,
) -> tuple[ActionLayerResult, dict[str, np.ndarray]]:
    """Solve, check and return executable commands for both teams.

    The two safety checks use the existing physical CW propagation.  Blue team
    separation is checked first; red team and red/ordinary-blue separation are
    checked against those resulting blue commands.  Capture proximity to the
    HVT remains a permitted adversarial event.
    """

    if not problem.joint_role_model or not problem.blue_players:
        raise ValueError("joint execution requires explicit blue roles and players")
    if backend not in ("open_loop", "admm_closed_loop"):
        raise ValueError("joint execution requires an explicit open or feedback backend")
    game = build_game_problem_from_action_input(problem, config)
    if backend == "admm_closed_loop":
        game.horizon = int(config.horizon)
    if backend == "open_loop":
        solved = OpenLoopNashSolver(game, config).solve()
        commands = {cid: np.asarray(u, dtype=float).copy() for cid, u in solved.actions_dv.items()}
        plans = {cid: np.asarray(u, dtype=float).copy() for cid, u in solved.planned_controls.items()}
        states = {cid: np.asarray(x, dtype=float).copy() for cid, x in solved.planned_states.items()}
        diagnostics = dict(solved.diagnostics)
    else:
        if not (config.enable_exact_coupled_gne and config.enable_distributed_coupled_gne
                and config.coupled_gne_admm_formulation == "state_control"):
            raise ValueError("joint feedback requires exact coupled state-control ADMM")
        solved = CoupledFeedbackNashSolver(game, config).solve()
        K = solved.feedback_K
        plans = {cid: np.asarray(u, dtype=float).copy() for cid, u in solved.planned_controls.items()}
        states = {cid: np.asarray(x, dtype=float).copy() for cid, x in solved.planned_states.items()}
        u0 = {cid: plans[cid][0] for cid in game.ids}
        x0 = {cid: states[cid][0] for cid in game.ids}
        live = {cid: np.asarray(problem.execution_measurement_states.get(
            cid, game.player(cid).state), dtype=float).reshape(6) for cid in game.ids}
        if not all(np.isfinite(state).all() for state in live.values()):
            raise ValueError("non-finite execution measurement")
        commands = apply_feedback_control(K, u0, x0, live, agent_order=game.ids)
        diagnostics = dict(solved.diagnostics)
        diagnostics["live_control_path"] = "exact_coupled_feedback_gne"
        diagnostics["feedback_measurement_delta"] = {
            cid: (live[cid] - x0[cid]).copy() for cid in game.ids}
        diagnostics["feedback_action_correction"] = {
            cid: (np.asarray(commands[cid]) - u0[cid]).copy() for cid in game.ids}
    raw_commands = {cid: np.asarray(commands[cid], dtype=float).copy() for cid in game.ids}
    clipped_ids = []
    for cid in game.ids:
        if cid not in commands or not np.isfinite(commands[cid]).all():
            raise RuntimeError(f"joint solver returned no finite control for {cid}")
        cap = min(float(game.player(cid).fuel), float(game.player(cid).max_impulse))
        norm = float(np.linalg.norm(commands[cid]))
        if norm > cap + 1.0e-9:
            commands[cid] *= cap / norm if norm else 0.0
            clipped_ids.append(cid)

    if midterm_pulse_only:
        # The midterm baseline contains pulse/fuel limits only. Proximity is
        # adjudicated as an encounter event, not silently imposed as a game
        # feasibility constraint or a post-solve safety filter.
        diagnostics.update({
            "joint_execution": True,
            "role_cost_model": game.role_cost_model,
            "all_player_ids": list(game.ids),
            "red_player_ids": list(game.red_ids),
            "blue_player_ids": list(game.blue_ids),
            "raw_joint_actions_dv": raw_commands,
            "executed_joint_actions_dv": {cid: u.copy() for cid, u in commands.items()},
            "joint_planned_states": states,
            "joint_planned_controls": plans,
            "safety_filter_adjusted_ids": [],
            "pulse_or_fuel_clipped_ids": clipped_ids,
            "safety_takeover": False,
            "joint_plan_certified": bool(diagnostics.get("converged", False)),
            "optimality_certificate_applies_to_executed": bool(
                diagnostics.get("converged", False) and not clipped_ids
                and all(np.linalg.norm(value) <= 1e-12 for value in
                        diagnostics.get("feedback_measurement_delta", {}).values())),
            "certificate_scope": "one local finite-horizon pulse/fuel game at the current state",
        })
        return ActionLayerResult(
            actions_dv={cid: commands[cid] for cid in game.red_ids},
            requested_backend=backend,
            resolved_backend=backend,
            planned_states={cid: states[cid] for cid in game.red_ids},
            planned_controls={cid: plans[cid] for cid in game.red_ids},
            diagnostics=diagnostics,
        ), {cid: commands[cid] for cid in game.blue_ids}

    blue_ids = set(game.blue_ids)
    blue_problem = replace(
        problem,
        controlled={cid: problem.blue_players[cid] for cid in blue_ids},
        linear_models={cid: {"A": game.model(cid)[0], "B": game.model(cid)[1]} for cid in blue_ids},
        reference_trajectories={cid: game.references[cid] for cid in blue_ids},
        opponent_trajectories={},
        comm_neighbors={cid: tuple(other for other in blue_ids if other != cid) for cid in blue_ids},
        rule_actions={cid: np.asarray(blue_rule_actions[cid], dtype=float) for cid in blue_ids},
        intent_parameters={},
        safety_distance=float(problem.safety_distance),
    )
    blue_commands, blue_changed, blue_audit = _execution_safety_filter(
        blue_problem, {cid: commands[cid] for cid in blue_ids},
        planned_controls={cid: plans[cid] for cid in blue_ids}, config=config,
    )
    blue_predictions = {}
    for cid in blue_ids:
        seq = plans[cid].copy()
        seq[0] = blue_commands[cid]
        if game.player(cid).role != "hvt":
            blue_predictions[cid] = game.rollout_one(cid, seq)[:, :3]
    red_problem = replace(problem, opponent_trajectories=blue_predictions)
    red_commands, red_changed, red_audit = _execution_safety_filter(
        red_problem, {cid: commands[cid] for cid in game.red_ids},
        planned_controls={cid: plans[cid] for cid in game.red_ids}, config=config,
    )
    executed = {**red_commands, **blue_commands}
    changed = sorted(set(red_changed) | set(blue_changed))
    source_certified = bool(diagnostics.get("converged", False))
    executable_certified = bool(source_certified and not changed
        and blue_audit["optimality_certificate_applies_to_executed"]
        and red_audit["optimality_certificate_applies_to_executed"])
    diagnostics.update({
        "joint_execution": True,
        "role_cost_model": game.role_cost_model,
        "all_player_ids": list(game.ids),
        "red_player_ids": list(game.red_ids),
        "blue_player_ids": list(game.blue_ids),
        "raw_joint_actions_dv": raw_commands,
        "executed_joint_actions_dv": {cid: u.copy() for cid, u in executed.items()},
        "joint_planned_states": states,
        "joint_planned_controls": plans,
        "blue_safety_filter": blue_audit,
        "red_safety_filter": red_audit,
        "safety_filter_adjusted_ids": changed,
        "safety_takeover": bool(changed or blue_audit["unrecoverable"] or red_audit["unrecoverable"]),
        "optimality_certificate_applies_to_executed": executable_certified,
        "joint_plan_certified": source_certified,
        "certificate_scope": "one local finite-horizon game at the current state",
    })
    result = ActionLayerResult(
        actions_dv={cid: executed[cid] for cid in game.red_ids},
        requested_backend=backend,
        resolved_backend=backend,
        planned_states={cid: states[cid] for cid in game.red_ids},
        planned_controls={cid: plans[cid] for cid in game.red_ids},
        diagnostics=diagnostics,
    )
    return result, {cid: executed[cid] for cid in game.blue_ids}
