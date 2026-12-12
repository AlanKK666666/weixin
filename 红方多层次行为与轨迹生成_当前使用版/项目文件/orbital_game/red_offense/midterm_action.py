"""Persistent two-cycle pulse/fuel actions for the opt-in midterm chain.

Legacy controllers and their distance-constrained configurations are untouched.
After a successful solve the cache stores the finite-horizon nominal states,
controls and stage feedback gains. Within the two-cycle window, normal state
propagation reuses stage=1 without requiring the numeric reference array to be
bit-identical. Discrete target/phase/membership/objective changes, fuel
permission changes and active-set / constraint-activity changes still invalidate.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
import numpy as np

from ..action_layer.game_problem import build_game_problem_from_action_input
from ..action_layer.open_loop_nash import OpenLoopNashSolver
from ..action_layer.feedback_gne_coupled import CoupledFeedbackNashSolver
from ..action_layer.feedback_gne_live import apply_feedback_control
from ..action_layer.joint_constrained_feedback_nash import (
    evaluate_stage1_policy, solve_joint_constrained_feedback_nash, supports_joint_quadratic,
)

CFN_MODE = "constrained_feedback_nash_v1"


def _uses_cfn(config, backend, joint) -> bool:
    return bool(joint and backend == "admm_closed_loop"
                and str(getattr(config, "joint_feedback_mode", "coupled_riccati_v1")) == CFN_MODE)


def evidence_digest(value):
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
        default=lambda item: item.tolist() if isinstance(item, np.ndarray) else
        item.item() if isinstance(item, np.generic) else asdict(item),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def game_problem_id(game):
    return evidence_digest(asdict(game))


def _control_utilization(plan, players, max_impulse) -> float:
    util = 0.0
    for cid, seq in plan.items():
        fuel = float(players[cid].fuel) if hasattr(players[cid], "fuel") else float("inf")
        cap = max(min(float(max_impulse), fuel), 1.0e-12)
        mags = np.linalg.norm(np.asarray(seq, dtype=float).reshape(-1, 3), axis=1)
        if mags.size:
            util = max(util, float(np.max(mags) / cap))
    return util


class MidtermActionMemory:
    def __init__(self):
        self.invalidate()

    def invalidate(self, reason: str | None = None):
        self.signature = None
        self.game = None
        self.solved = None
        self.start_frame = -1
        self.problem_id = None
        self.stored_nominal_states = None
        self.stored_nominal_controls = None
        self.stored_feedback_K_seq = None
        self.stored_participant_fuels = None
        self.stored_max_util = None
        self.cfn_result = None
        self.red_policy = None
        self.last_invalidate_reason = reason

    def _discrete_signature(self, problem, config, backend, joint, reds, blues,
                            refresh_on_blue_change):
        """Identity that must force a replan — not the drifting reference array."""
        phase_sig = tuple(sorted(
            (cid,
             (problem.intent_parameters.get(cid) or {}).get("phase"),
             (problem.intent_parameters.get(cid) or {}).get("stage_role"),
             (problem.intent_parameters.get(cid) or {}).get("target_id"))
            for cid in reds))
        objective_sig = (
            str(getattr(config, "reference_mode", "legacy_behavior_seed")),
            str(getattr(config, "objective_version", "legacy_v1")),
            float(config.state_track_w), float(config.velocity_track_w),
            float(config.control_effort_w), float(config.behavior_seed_w),
        )
        fuel_permission = tuple(sorted(
            (cid, True) for cid in (*reds, *blues)
        ))
        # Participant set identity (ids only); fuel magnitude changes handled separately.
        participant_sig = (tuple(reds), tuple(blues))
        blue_sig = ()
        if joint or refresh_on_blue_change:
            blue_sig = (
                tuple(sorted(problem.blue_target_ids.items())),
                tuple(sorted(problem.blue_intents.items())),
                tuple(sorted(problem.blue_roles.items())),
            )
        return (
            backend, joint, participant_sig,
            tuple(sorted(problem.assignments.items())),
            tuple(sorted(problem.intents.items())),
            phase_sig, objective_sig, fuel_permission, blue_sig,
            # Config identity without relying on object id.
            (
                config.backend, config.horizon, config.open_loop_horizon,
                float(config.control_effort_w), float(config.state_track_w),
                float(config.velocity_track_w), float(config.behavior_seed_w),
                str(getattr(config, "reference_mode", "legacy_behavior_seed")),
                str(getattr(config, "objective_version", "legacy_v1")),
                bool(config.joint_nash_validation_mode),
                bool(config.enable_exact_coupled_gne),
                bool(config.enable_distributed_coupled_gne),
                str(config.coupled_gne_admm_formulation),
                str(getattr(config, "joint_feedback_mode", "coupled_riccati_v1")),
                str(getattr(config, "red_feedback_execution", "legacy_v1")),
            ),
        )

    def command(self, problem, config, backend, frame_id, *, joint, refresh_on_blue_change=False):
        if config.horizon != 2 or config.open_loop_horizon != 2:
            raise ValueError("midterm comparison requires a two-cycle horizon")
        reds = {k: v for k, v in problem.controlled.items() if v.fuel > 1e-12}
        blues = {k: v for k, v in problem.blue_players.items() if v.fuel > 1e-12} if joint else {}
        p = replace(
            problem, controlled=reds, blue_players=blues,
            nash_validation_mode=False, safety_distance=0.,
            opponent_clearance=0., max_range=1e12, joint_role_model=joint,
        )
        signature = self._discrete_signature(
            problem, config, backend, joint, reds, blues, refresh_on_blue_change)
        stage = frame_id - self.start_frame
        replan_reason = None
        replan = False
        if self.signature is None:
            pending = getattr(self, "_pending_replan_reason", None)
            self._pending_replan_reason = None
            prior = self.last_invalidate_reason
            replan, replan_reason = True, (
                pending or (f"after_invalidate:{prior}" if prior else "cold_start"))
        elif signature != self.signature:
            replan, replan_reason = True, "discrete_identity_changed"
        elif stage not in (0, 1):
            replan, replan_reason = True, "horizon_elapsed"
        else:
            # Fuel permission / large fuel drop vs stored solve-time fuel.
            if self.stored_participant_fuels is not None:
                for cid in (*reds, *blues):
                    prev = self.stored_participant_fuels.get(cid)
                    cur = float((reds.get(cid) or blues[cid]).fuel)
                    if prev is None:
                        replan, replan_reason = True, "participant_fuel_permission_changed"
                        break
                    # New controller appeared or fuel increased (reset) → replan.
                    if cur > prev + 1e-9:
                        replan, replan_reason = True, "fuel_increased"
                        break
            # Constraint activity: if stage-1 would need a different active set
            # because remaining fuel cannot support the stored pulse, replan.
            # (The constrained feedback Nash policy takes the live remaining fuel
            # as an argument of gamma_1, so it needs no replan for that.)
            # The exact remaining-stage policy also takes live remaining fuel.
            exact_red = bool(self.red_policy is not None and self.red_policy.diagnostics[
                "red_feedback_policy"]["mode"] == "unified_local_exact_v1")
            if (not replan and stage == 1 and self.stored_nominal_controls is not None
                    and not _uses_cfn(config, backend, joint) and not exact_red):
                for cid in self.stored_nominal_controls:
                    agent = reds.get(cid) or blues.get(cid)
                    if agent is None:
                        replan, replan_reason = True, "participant_set_changed"
                        break
                    pulse = np.asarray(self.stored_nominal_controls[cid][1], dtype=float)
                    cap = min(float(agent.fuel), float(problem.max_impulse))
                    if float(np.linalg.norm(pulse)) > cap + 1e-9:
                        replan, replan_reason = True, "constraint_activity_changed_insufficient_fuel"
                        break

        if replan:
            self.invalidate(replan_reason)
            self.game = build_game_problem_from_action_input(p, config)
            self.game.horizon = 2
            self.problem_id = game_problem_id(self.game)
            if not self.game.ids:
                return {}, {
                    "converged": False, "rule_takeover": False,
                    "failure_reason": "no_control_permission",
                    "replan_reason": replan_reason, "replanned": True,
                    "plan_stage": 0, "solve_frame_id": frame_id,
                }
            if backend == "open_loop":
                solver = OpenLoopNashSolver(self.game, config)
                self.solved = solver.solve()
                d = self.solved.diagnostics
                if not joint:
                    d["joint_nash_certified"] = False
                    base_ok = bool(
                        d["best_response_residual"] <= solver.br_tol
                        and d["primal_violation"] <= 1e-6
                        and d["dual_feasibility_violation"] <= 0
                        and d["complementarity_residual"] <= 1e-6
                        and d["complementarity_product_residual"] <= 1e-6
                    )
                    if d.get("used_separable_constrained_qp"):
                        # Primary's own certificate: natural residual of the convex
                        # constrained QP (pulse balls + fuel), not the FD projected
                        # residual (which mis-handles jointly active ball+fuel normals)
                        # and not the independent auditor's code.
                        qp_info = d.get("separable_qp_info") or {}
                        per = qp_info.get("per_player") or {}
                        nat_ok = bool(per) and all(bool(v.get("certified")) for v in per.values())
                        d["stationarity_certificate"] = "primary_natural_residual_v1"
                        d["red_optimality_verified"] = bool(base_ok and nat_ok)
                    else:
                        d["stationarity_certificate"] = "fd_projected_residual_v2"
                        d["red_optimality_verified"] = bool(
                            base_ok
                            and d["stationarity_residual_normalized"] <= solver.stationarity_tol
                        )
                d["certificate_rejection_class"] = (
                    None if d.get("red_optimality_verified", d.get("converged")) else "open_loop_kkt"
                )
            elif _uses_cfn(config, backend, joint):
                scope_ok, scope_reason = supports_joint_quadratic(self.game)
                if not scope_ok:
                    self.invalidate(f"joint_cfn_scope:{scope_reason}")
                    return dict(problem.rule_actions), {
                        "converged": False, "rule_takeover": True, "joint_execution": False,
                        "joint_feedback_mode": CFN_MODE,
                        "certificate_rejection_class": f"joint_cfn_scope:{scope_reason}",
                        "failure_reason": f"joint_cfn_scope:{scope_reason}",
                        "replan_reason": replan_reason, "replanned": True,
                        "plan_stage": 0, "solve_frame_id": frame_id,
                        "optimality_certificate_applies_to_executed": False,
                    }
                self.solved = solve_joint_constrained_feedback_nash(self.game)
                self.cfn_result = self.solved
                d = self.solved.diagnostics
                d["joint_feedback_mode"] = CFN_MODE
                admm_ok = bool((d.get("distributed_admm_same_problem") or {}).get("agrees_1e-6"))
                if d.get("converged") and not admm_ok:
                    d["converged"] = False
                    d["feedback_nash_claim"] = False
                    d["certificate_rejection_class"] = "admm_same_problem_disagrees"
                    d["convergence_reason"] = "admm_same_problem_disagrees"
                d["boundary_feedback_status"] = "constrained_stagewise_feedback_nash"
            else:
                # Constrained nominal open-loop first; feedback gains must be
                # judged against pulse/fuel activity (not post-clip equilibria).
                ol_solver = OpenLoopNashSolver(self.game, config)
                ol = ol_solver.solve()
                ol_d = ol.diagnostics
                if ol_d.get("used_separable_constrained_qp"):
                    per = (ol_d.get("separable_qp_info") or {}).get("per_player") or {}
                    stat_ok = bool(per) and all(bool(v.get("certified")) for v in per.values())
                else:
                    stat_ok = (ol_d.get("stationarity_residual_normalized", 1.0)
                               <= ol_solver.stationarity_tol)
                ol_ok = bool(
                    stat_ok
                    and ol_d.get("best_response_residual", 1.0) <= ol_solver.br_tol
                    and ol_d.get("primal_violation", 1.0) <= 1e-6
                )
                nominal = ol.planned_controls
                max_util = _control_utilization(
                    nominal, {cid: self.game.player(cid) for cid in self.game.ids},
                    problem.max_impulse)
                red_mode = str(getattr(config, "red_feedback_execution", "legacy_v1"))
                red_separable = bool(
                    not joint and not self.game.blue_ids
                    and float(self.game.safety_distance) <= 0.0
                    and ol_d.get("used_separable_constrained_qp"))
                if red_mode != "legacy_v1" and red_separable:
                    from orbital_game.action_layer.red_feedback_policy import (
                        solve_red_feedback_policy,
                    )
                    if ol_ok:
                        self.solved = solve_red_feedback_policy(
                            self.game, nominal_controls=nominal, mode=red_mode)
                        self.red_policy = self.solved
                        d = self.solved.diagnostics
                    else:
                        self.solved = ol
                        d = self.solved.diagnostics
                        d["converged"] = False
                        d["certificate_rejection_class"] = "constrained_nominal_open_loop_failed"
                    d["red_optimality_verified"] = bool(d.get("converged"))
                    d["constrained_nominal_open_loop"] = {
                        "red_optimality_verified": ol_ok,
                        "max_control_utilization": float(max_util),
                        "best_response_residual": ol_d.get("best_response_residual"),
                    }
                    solver = None
                else:
                    solver = CoupledFeedbackNashSolver(
                        self.game, config, nominal_controls=nominal)
                    self.solved = solver.solve()
                    d = self.solved.diagnostics
            if (backend != "open_loop" and not _uses_cfn(config, backend, joint)
                    and self.red_policy is None):
                d["constrained_nominal_open_loop"] = {
                    "red_optimality_verified": ol_ok,
                    "max_control_utilization": float(max_util),
                    "stationarity_residual_normalized": ol_d.get(
                        "stationarity_residual_normalized"),
                    "best_response_residual": ol_d.get("best_response_residual"),
                }
                # Split rejection reasons (do not lump everything as ADMM failure).
                caps_ok = bool(d.get("controls_within_caps", False))
                dist_ok = bool(d.get("distributed_stage_admm", {}).get("all_stages_converged", True))
                if not ol_ok:
                    d["converged"] = False
                    d["certificate_rejection_class"] = "constrained_nominal_open_loop_failed"
                    d["convergence_reason"] = "constrained_nominal_open_loop_failed"
                elif max_util > 0.999 or not caps_ok:
                    # Keep 0.999 meaning for unconstrained Riccati.  On midterm
                    # separable red-only problems, replace with constrained-QP
                    # local feedback (same pulse/fuel problem as open-loop).
                    separable = (
                        not joint
                        and not self.game.blue_ids
                        and float(self.game.safety_distance) <= 0.0
                        and bool(ol_d.get("used_separable_constrained_qp"))
                    )
                    if separable:
                        from orbital_game.action_layer.constrained_qp_feedback import (
                            solve_constrained_qp_feedback,
                        )
                        qp_fb = solve_constrained_qp_feedback(
                            self.game, nominal_controls=nominal)
                        self.solved = qp_fb
                        d = dict(qp_fb.diagnostics)
                        d["constrained_nominal_open_loop"] = {
                            "red_optimality_verified": ol_ok,
                            "max_control_utilization": float(max_util),
                            "stationarity_residual_normalized": ol_d.get(
                                "stationarity_residual_normalized"),
                            "best_response_residual": ol_d.get("best_response_residual"),
                        }
                        d["replaced_unconstrained_riccati"] = True
                        d["original_0_999_gate_triggered"] = True
                        if not d.get("converged", False):
                            d["certificate_rejection_class"] = (
                                d.get("certificate_rejection_class")
                                or "constrained_qp_feedback_kkt_or_linearization"
                            )
                    else:
                        d["boundary_feedback_status"] = (
                            "incomplete_unconstrained_riccati_on_active_caps"
                        )
                        d["converged"] = False
                        d["controls_within_caps"] = False
                        d["certificate_rejection_class"] = (
                            "pulse_or_fuel_cap_active_unconstrained_riccati"
                        )
                        d["convergence_reason"] = "controls_within_caps_false"
                elif not dist_ok:
                    d["converged"] = False
                    d["certificate_rejection_class"] = "admm_stage_residual"
                elif not d.get("converged", False):
                    d["certificate_rejection_class"] = "feedback_kkt_or_shared_constraint"
                else:
                    d["certificate_rejection_class"] = None
                    d["boundary_feedback_status"] = "interior_or_certified"
            self.signature = signature
            self.start_frame = frame_id
            stage = 0
            self.stored_nominal_states = {
                cid: np.asarray(self.solved.planned_states[cid], dtype=float).copy()
                for cid in self.game.ids}
            self.stored_nominal_controls = {
                cid: np.asarray(self.solved.planned_controls[cid], dtype=float).copy()
                for cid in self.game.ids}
            self.stored_feedback_K_seq = (
                {cid: [np.asarray(K, dtype=float).copy() for K in self.solved.feedback_K_seq[cid]]
                 for cid in self.game.ids}
                if backend == "admm_closed_loop" and getattr(self.solved, "feedback_K_seq", None)
                else None)
            self.stored_participant_fuels = {
                cid: float((reds.get(cid) or blues[cid]).fuel) for cid in self.game.ids}
            self.stored_max_util = _control_utilization(
                self.stored_nominal_controls,
                {cid: self.game.player(cid) for cid in self.game.ids},
                problem.max_impulse,
            )
        else:
            replan_reason = "reuse_same_solve"

        solved, game = self.solved, self.game
        diag = dict(solved.diagnostics)
        diag.update({
            "constraint_profile": "midterm_pulse_fuel",
            "solve_cert_version": diag.get("solve_cert_version") or "constrained_qp_v1_20261013",
            "joint_execution": joint,
            "solve_frame_id": self.start_frame,
            "plan_stage": stage,
            "problem_id": self.problem_id,
            "replanned": replan,
            "replan_reason": replan_reason,
            "all_player_ids": list(game.ids),
            "certificate_scope": (
                "local two-cycle numerical game" if joint
                else "red control against externally predicted blue rules; no joint red-blue Nash claim"
            ),
            "joint_planned_controls": self.stored_nominal_controls or solved.planned_controls,
            "joint_planned_states": self.stored_nominal_states or solved.planned_states,
            "cache_stores_nominal_plan": True,
        })
        accepted = bool(diag.get("red_optimality_verified", diag.get("converged", False)))
        diag["action_solution_verified"] = accepted
        diag["reference_diagnostics"] = {
            cid: dict((problem.intent_parameters.get(cid) or {}).get("action_reference_diagnostics") or {})
            for cid in game.ids}
        diag["objective_signature"] = {
            "reference_mode": str(getattr(config, "reference_mode", "legacy_behavior_seed")),
            "objective_version": str(getattr(config, "objective_version", "legacy_v1")),
            "state_track_w": float(config.state_track_w),
            "velocity_track_w": float(config.velocity_track_w),
            "control_effort_w": float(config.control_effort_w),
            "behavior_seed_w": float(config.behavior_seed_w),
            "player_velocity_track_w": {
                cid: float(getattr(game.player(cid), "velocity_track_w", None)
                           if getattr(game.player(cid), "velocity_track_w", None) is not None
                           else game.velocity_track_w)
                for cid in game.ids
            },
            "objective_scale_diagnostics": dict(getattr(game, "objective_scale_diagnostics", {}) or {}),
        }
        phase_sig = signature[5]
        diag["phase_signature"] = {
            cid: {"phase": phase, "stage_role": role, "target_id": target}
            for cid, phase, role, target in phase_sig
        }
        if not accepted:
            diag.update(
                rule_takeover=True, joint_execution=False,
                execution_mode="red_blue_rules",
                optimality_certificate_applies_to_executed=False,
            )
            if (backend == "admm_closed_loop" and not joint
                    and str(getattr(config, "red_feedback_execution", "legacy_v1")) != "legacy_v1"):
                diag["red_feedback_execution_mode"] = "rule_takeover"
            # Keep rejection class; do not invent ADMM failure when caps are the cause.
            self.invalidate(diag.get("certificate_rejection_class") or "solve_rejected")
            return dict(problem.rule_actions), diag

        planned = {cid: self.stored_nominal_controls[cid][stage].copy() for cid in game.ids}
        nominal = {cid: self.stored_nominal_states[cid][stage] for cid in game.ids}
        live = {cid: (reds.get(cid) or blues[cid]).state for cid in game.ids}
        raw = planned
        stage1_exec_ok = True
        if backend == "admm_closed_loop" and self.cfn_result is not None:
            res = self.cfn_result
            ids = list(res.model.ids)
            if replan:
                policy = {
                    "problem_id": self.problem_id,
                    "solve_frame_id": self.start_frame,
                    "agent_order": ids,
                    "joint_feedback_mode": CFN_MODE,
                    "stage0_controls": {c: self.stored_nominal_controls[c][0] for c in ids},
                    "stage1_policy": res.stage1_policy,
                    "K_seq": self.stored_feedback_K_seq,
                    "nominal_states": self.stored_nominal_states,
                    "nominal_controls": self.stored_nominal_controls,
                }
                diag["feedback_policy"] = policy
                diag["feedback_policy_sha256"] = evidence_digest(policy)
            diag["feedback_state_delta"] = {cid: live[cid] - nominal[cid] for cid in game.ids}
            if stage == 1:
                x1_live = np.concatenate([np.asarray(live[c], dtype=float) for c in ids])
                f1_live = np.array([float((reds.get(c) or blues[c]).fuel) for c in ids])
                ev = evaluate_stage1_policy(res, x1_live, f1_live)
                raw = {c: np.asarray(ev["v"][3 * i:3 * i + 3], dtype=float).copy()
                       for i, c in enumerate(ids)}
                stage1_exec_ok = bool(ev["exact_ok"])
                diag["stage1_policy_execution"] = {
                    "mode": ev["mode"], "chart_vs_exact_mps": ev["chart_vs_exact_mps"],
                    "exact_ok": ev["exact_ok"],
                    "exact_active_ids": [ids[i] for i in ev["exact_active"]],
                    "caps_live": ev["caps"], "x1_live": x1_live, "f1_live": f1_live,
                    "v_executed": ev["v"],
                }
                diag["feedback_action_correction"] = {cid: raw[cid] - planned[cid] for cid in ids}
                if not stage1_exec_ok:
                    diag.update(
                        rule_takeover=True, joint_execution=False, execution_mode="red_blue_rules",
                        action_solution_verified=False,
                        optimality_certificate_applies_to_executed=False,
                        certificate_rejection_class="stage1_policy_evaluation_failed",
                    )
                    self.invalidate("stage1_policy_evaluation_failed")
                    return dict(problem.rule_actions), diag
        elif backend == "admm_closed_loop" and self.red_policy is not None:
            from orbital_game.action_layer.red_feedback_policy import (
                CHART_POS_M, CHART_VEL_MPS, exact_remaining_policy, map_local_action,
                nominal_stage_fuels, stage_cap, verify_local_online,
            )
            rp = self.red_policy
            rp_diag = rp.diagnostics["red_feedback_policy"]
            red_mode = rp_diag["mode"]
            if replan:
                policy = {
                    "problem_id": self.problem_id,
                    "solve_frame_id": self.start_frame,
                    "agent_order": list(game.ids),
                    "red_feedback_execution": red_mode,
                    "K_seq": self.stored_feedback_K_seq,
                    "nominal_states": self.stored_nominal_states,
                    "nominal_controls": self.stored_nominal_controls,
                }
                diag["feedback_policy"] = policy
                diag["feedback_policy_sha256"] = evidence_digest(policy)
            dx = {cid: np.asarray(live[cid], dtype=float) - np.asarray(nominal[cid], dtype=float)
                  for cid in game.ids}
            diag["feedback_state_delta"] = dx
            exec_mode = "replan_stage0_at_solve_state"
            if stage == 1:
                live_f = {cid: max(0.0, float(game.player(cid).fuel) - (
                    self.stored_participant_fuels[cid] - float((reds.get(cid) or blues[cid]).fuel)))
                    for cid in game.ids}
                nom_f = nominal_stage_fuels(game, self.stored_nominal_controls, 1)
                stage_rec = next((s for s in rp_diag["local_stages"] if s["stage"] == 1), None)
                reasons = []
                if not (stage_rec and stage_rec["certified"]):
                    reasons.append("local_uncertified")
                if any(float(np.max(np.abs(dx[c][:3]))) > CHART_POS_M
                       or float(np.max(np.abs(dx[c][3:]))) > CHART_VEL_MPS for c in game.ids):
                    reasons.append("outside_verified_feedback_chart")
                if any(abs(stage_cap(game, c, live_f[c]) - stage_cap(game, c, nom_f[c])) > 1e-9
                       for c in game.ids):
                    reasons.append("fuel_cap_changed")
                online = None
                if not reasons:
                    u_loc = {c: map_local_action(
                        planned[c], rp.gains[1][c], dx[c],
                        saturated=bool(stage_rec["per_player"][c]["saturated"]),
                        cap=stage_cap(game, c, live_f[c])) for c in game.ids}
                    online = verify_local_online(game, 1, live, live_f, u_loc)
                    if online["ok"]:
                        raw = u_loc
                        exec_mode = "local_feedback"
                    else:
                        reasons.append("local_online_check_failed")
                exact = None
                if reasons:
                    if red_mode != "unified_local_exact_v1":
                        reason = "red_local_feedback_unavailable:" + "+".join(reasons)
                        self.invalidate(reason)
                        self._pending_replan_reason = reason
                        return self.command(
                            problem, config, backend, frame_id, joint=joint,
                            refresh_on_blue_change=refresh_on_blue_change,
                        )
                    exact = exact_remaining_policy(game, 1, live, live_f)
                    if exact["ok"]:
                        raw = {c: exact["actions"][c].copy() for c in game.ids}
                        exec_mode = "exact_policy_evaluation"
                    else:
                        exec_mode = "rule_takeover"
                diag["red_feedback_stage1"] = {
                    "mode": exec_mode, "local_unavailable_reasons": reasons,
                    "live_usable_fuel": live_f, "nominal_stage_fuel": nom_f,
                    "local_online_check": online,
                    "exact": None if exact is None else {k: v for k, v in exact.items() if k != "actions"},
                }
                if exec_mode == "rule_takeover":
                    cls = "red_exact_policy_failed:" + str(exact.get("reason"))
                    diag.update(
                        rule_takeover=True, joint_execution=False, execution_mode="red_blue_rules",
                        action_solution_verified=False, red_feedback_execution_mode="rule_takeover",
                        optimality_certificate_applies_to_executed=False,
                        certificate_rejection_class=cls,
                    )
                    self.invalidate(cls)
                    return dict(problem.rule_actions), diag
            diag["red_feedback_execution_mode"] = exec_mode
            diag["feedback_action_correction"] = {cid: raw[cid] - planned[cid] for cid in game.ids}
            stage1_exec_ok = exec_mode != "rule_takeover"
        elif backend == "admm_closed_loop":
            if replan:
                policy = {
                    "problem_id": self.problem_id,
                    "solve_frame_id": self.start_frame,
                    "agent_order": list(game.ids),
                    "K_seq": self.stored_feedback_K_seq,
                    "nominal_states": self.stored_nominal_states,
                    "nominal_controls": self.stored_nominal_controls,
                }
                diag["feedback_policy"] = policy
                diag["feedback_policy_sha256"] = evidence_digest(policy)
            # Guard: never apply a gain bundle from another problem_id.
            if diag.get("feedback_policy") and diag["feedback_policy"].get("problem_id") != self.problem_id:
                diag.update(
                    rule_takeover=True, action_solution_verified=False,
                    optimality_certificate_applies_to_executed=False,
                    certificate_rejection_class="stale_feedback_gain_mixed_problem",
                    failure_reason="stale_feedback_gain_mixed_problem",
                )
                self.invalidate("stale_feedback_gain_mixed_problem")
                return dict(problem.rule_actions), diag
            gains = {cid: self.stored_feedback_K_seq[cid][stage] for cid in game.ids}
            raw = apply_feedback_control(gains, planned, nominal, live, agent_order=game.ids)
            diag["feedback_gain"] = gains
            diag["feedback_state_delta"] = {cid: live[cid] - nominal[cid] for cid in game.ids}
            diag["feedback_action_correction"] = {cid: raw[cid] - planned[cid] for cid in game.ids}
            # Constrained-QP feedback: for steps whose nominal pulse lies on the
            # active ball (positive multiplier), the local chart lives on that
            # sphere; execute the retraction of the linear law onto it.  This is
            # the same active set, not a post-solve clip of an unconstrained law.
            retracted = []
            if diag.get("boundary_feedback_status") == "constrained_qp_feedback" and not replan:
                # Certificate covers only the verified chart radius (registered:
                # |dpos| <= 5 m, |dvel| <= 2e-3 m/s per axis); outside → re-solve.
                outside = any(
                    float(np.max(np.abs((live[c] - nominal[c])[:3]))) > 5.0
                    or float(np.max(np.abs((live[c] - nominal[c])[3:]))) > 2e-3
                    for c in game.ids)
                if outside:
                    self.invalidate("outside_verified_feedback_chart")
                    self._pending_replan_reason = "outside_verified_feedback_chart"
                    return self.command(
                        problem, config, backend, frame_id, joint=joint,
                        refresh_on_blue_change=refresh_on_blue_change,
                    )
            if diag.get("boundary_feedback_status") == "constrained_qp_feedback":
                act = (diag.get("active_set_by_stage") or [None, None])
                act = act[stage] if stage < len(act) else None
                for cid in game.ids:
                    if act and act.get(cid, {}).get("pulse_saturated", [False])[0]:
                        current = reds.get(cid) or blues[cid]
                        cap = min(current.fuel, problem.max_impulse)
                        nrm = float(np.linalg.norm(raw[cid]))
                        if nrm > 1e-12:
                            raw[cid] = raw[cid] * (cap / nrm)
                            retracted.append(cid)
            diag["active_manifold_retraction_ids"] = retracted
            # Crossing the applicable active set → re-solve, void old execution cert.
            active_bound_change = False
            for cid, u in raw.items():
                current = reds.get(cid) or blues[cid]
                cap = min(current.fuel, problem.max_impulse)
                if float(np.linalg.norm(u)) > cap + 1e-9:
                    active_bound_change = True
                    break
            if active_bound_change and not replan:
                self.invalidate("active_set_crossed_during_feedback")
                self._pending_replan_reason = "active_set_crossed_during_feedback"
                return self.command(
                    problem, config, backend, frame_id, joint=joint,
                    refresh_on_blue_change=refresh_on_blue_change,
                )

        clipped = []
        saturated = []
        commands = {}
        for cid, u in raw.items():
            current = reds.get(cid) or blues[cid]
            cap = min(current.fuel, problem.max_impulse)
            norm = float(np.linalg.norm(u))
            if norm > cap + 1e-9:
                clipped.append(cid)
                u = u * cap / norm
            if abs(norm - min(float(problem.max_impulse), float(current.fuel))) <= 1e-9 and norm > 1e-12:
                saturated.append(cid)
            commands[cid] = np.asarray(u, dtype=float).copy()
        delta = max((float(np.linalg.norm(live[c] - nominal[c])) for c in game.ids), default=0.0)

        # Cost diagnostics (shared objective definition for open/feedback).
        cost_terms = {}
        try:
            preds = game.rollout_all(self.stored_nominal_controls)
            cost_solver = OpenLoopNashSolver(game, config)
            for cid in game.ids:
                pl = game.player(cid)
                diff = preds[cid][1:] - game.references[cid][1:]
                pos_scale = max(500.0, 4.0 * float(game.safety_distance))
                vel_scale = max(1.0, float(pl.max_impulse) / max(game.dt, 1.0))
                ctrl_scale = max(float(pl.max_impulse), 1.0e-6)
                position = float(pl.track_w * np.sum((diff[:, :3] / pos_scale) ** 2))
                from orbital_game.action_layer.tgo_velocity_scale import player_velocity_track_w
                velocity = float(player_velocity_track_w(game, pl) * np.sum((diff[:, 3:] / vel_scale) ** 2))
                control = float(game.control_effort_w * np.sum(
                    (self.stored_nominal_controls[cid] / ctrl_scale) ** 2))
                total = float(cost_solver._player_cost(cid, self.stored_nominal_controls, preds))
                cost_terms[cid] = {
                    "position": position, "velocity": velocity, "control": control,
                    "total": total, "other_terms": total - (position + velocity + control),
                    "first_pulse_norm_mps": float(np.linalg.norm(commands[cid])),
                    "rule_pulse_norm_mps": float(np.linalg.norm(problem.rule_actions.get(cid, np.zeros(3)))),
                }
        except Exception as exc:  # noqa: BLE001
            cost_terms = {"error": f"{type(exc).__name__}: {exc}"}

        diag.update(
            rule_takeover=False,
            pulse_or_fuel_clipped_ids=clipped,
            saturated_impulse_ids=saturated,
            execution_mode="joint_optimized" if joint else "red_optimized_blue_rules",
            state_deviation_norm=delta,
            optimality_certificate_applies_to_executed=not clipped and delta <= 1e-8,
            feedback_policy_applied=backend == "admm_closed_loop",
            raw_joint_actions_dv=raw,
            executed_joint_actions_dv=commands,
            cost_term_breakdown=cost_terms,
        )
        if self.cfn_result is not None:
            # Stage 1 executes gamma_1(live x1, live fuel): the certified feedback
            # strategy itself, so live state deviation does not void it.
            diag["optimality_certificate_applies_to_executed"] = bool(
                not clipped and (delta <= 1e-8 if stage == 0 else stage1_exec_ok))
        if self.red_policy is not None and backend == "admm_closed_loop":
            # Executed action is the verified solution of the frozen remaining
            # problem at the live state (local map or exact evaluation).
            diag["optimality_certificate_applies_to_executed"] = bool(
                not clipped and (delta <= 1e-8 if stage == 0 else stage1_exec_ok))
        if clipped:
            diag["optimality_certificate_applies_to_executed"] = False
            diag["certificate_rejection_class"] = diag.get("certificate_rejection_class") or "execution_clip"
            self.invalidate("execution_clip")
        return commands, diag
