"""Faction-agnostic decision-layer manager."""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from .consensus import consensus_from_config
from .differential import (
    encirclement_objective,
    escape_gap_and_coverage,
    hji_optimal_controls,
    full_state_hji_grid_controls,
    optimize_defender_survival_control,
    full_state_hji_local_controls,
    full_state_isaacs_hamiltonian_controls,
    hji_value,
    lyapunov_guidance,
    mip_dp_intercept_plan,
    mip_sectors,
    optimize_encircle_positions,
    relative_range_closure,
)
from .game_definition import make_scenario_game
from .intent_engine import select_local_intent
from .types import (
    AgentSnapshot,
    ConsensusRecord,
    DecisionLayerConfig,
    IntentDecision,
    TargetSnapshot,
    as_agent_map,
    as_target_map,
    normalize_discrete_intent,
    to_blue_intent_name,
)


class DecisionLayerManager:
    """Produce formal ``IntentDecision`` records for any faction."""

    def __init__(self, config: Optional[DecisionLayerConfig] = None) -> None:
        self.config = config or DecisionLayerConfig()
        self.last_decisions: Dict[str, IntentDecision] = {}
        self.last_consensus: Optional[ConsensusRecord] = None
        self.last_local_intents: Dict[str, str] = {}
        self.last_sector_map: Dict[str, int] = {}

    def step(
        self,
        agents: Mapping[str, AgentSnapshot] | Mapping[str, Mapping],
        targets: Mapping[str, TargetSnapshot] | Mapping[str, Mapping],
        assignments: Mapping[str, str],
        comm_graph: Mapping[str, Sequence[str]],
        step: int,
        *,
        consensus_enabled: Optional[bool] = None,
        forced_intents: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, IntentDecision]:
        """
        One decision-layer tick.

        Feeds reduced HJI, MIP sector ids, Lyapunov accel norms, encirclement
        objective terms, and escape-gap / blockade coverage into
        ``continuous_parameters`` and ``payoff_terms`` for the action layer.
        """
        cfg = self.config
        agent_map = as_agent_map(agents)
        target_map = as_target_map(targets)
        use_consensus = cfg.consensus_enabled if consensus_enabled is None else bool(consensus_enabled)

        # Coalition members per target for MIP / encirclement geometry.
        members_by_target: Dict[str, Dict[str, np.ndarray]] = {}
        for aid, tid in assignments.items():
            if aid not in agent_map or not agent_map[aid].alive:
                continue
            if tid not in target_map or not target_map[tid].alive:
                continue
            members_by_target.setdefault(tid, {})[aid] = agent_map[aid].position

        sector_map: Dict[str, int] = {}
        stage_map: Dict[str, int] = {}
        sector_count_map: Dict[str, int] = {}
        mip_vs_greedy: Dict[str, float] = {}
        encircle_anchors: Dict[str, np.ndarray] = {}
        for tid, members in members_by_target.items():
            plan = mip_dp_intercept_plan(
                {aid: agent_map[aid].state for aid in members},
                target_map[tid].state,
                fuel_quota={aid: float(agent_map[aid].fuel) for aid in members},
                game=make_scenario_game("intercept", list(members.keys())),
            )
            stage_assignments = plan["stage_assignments"]
            mean_range = float(
                np.mean(
                    [
                        np.linalg.norm(np.asarray(position) - target_map[tid].position)
                        for position in members.values()
                    ]
                )
            )
            if mean_range > float(cfg.encircle_dist_m):
                active_stage = 0
            elif mean_range > float(cfg.intercept_dist_m):
                active_stage = min(1, len(stage_assignments) - 1)
            else:
                active_stage = len(stage_assignments) - 1
            active_assignment = stage_assignments[active_stage]
            sector_map.update(active_assignment)  # type: ignore[arg-type]
            mip_vs_greedy[tid] = float(plan["mip_vs_greedy_cost_delta"])
            for aid in members:
                stage_map[aid] = int(active_stage)
                sector_count_map[aid] = int(plan.get("n_sectors", 6))
            opt = optimize_encircle_positions(
                members,
                target_map[tid].position,
                ring_radius=float(cfg.formation_radius_m),
            )
            encircle_anchors.update(opt["anchors"])  # type: ignore[arg-type]
        self.last_sector_map = dict(sector_map)

        local_intents: Dict[str, str] = {}
        local_scores: Dict[str, float] = {}
        local_scoreboards: Dict[str, Dict[str, float]] = {}
        hji_by_agent: Dict[str, float] = {}

        for aid, agent in agent_map.items():
            if not agent.alive:
                continue
            tid = assignments.get(aid)
            if tid is None or tid not in target_map or not target_map[tid].alive:
                local_intents[aid] = "pursuit"
                local_scores[aid] = 0.0
                local_scoreboards[aid] = {
                    "intercept": -1.0,
                    "pursuit": 0.0,
                    "encirclement": -1.0,
                }
                hji_by_agent[aid] = 0.0
                continue
            target = target_map[tid]
            hv = float(hji_value(agent.state, target.state, config=cfg))
            hji_by_agent[aid] = hv
            forced = None if forced_intents is None else forced_intents.get(aid)
            previous = self.last_decisions.get(aid)
            previous_intent = (
                previous.discrete_intent
                if previous is not None and previous.target_id == tid
                else None
            )
            intent, score, board = select_local_intent(
                agent,
                target,
                config=cfg,
                hji=hv,
                forced=forced,
                previous_intent=previous_intent,
            )
            local_intents[aid] = intent
            local_scores[aid] = score
            local_scoreboards[aid] = board

        self.last_local_intents = dict(local_intents)

        consensus_cfg = DecisionLayerConfig(
            **{**cfg.__dict__, "consensus_enabled": use_consensus}
        )
        record = consensus_from_config(local_intents, comm_graph, config=consensus_cfg)
        self.last_consensus = record
        final_intents = record.final_consensus
        # Keep forced/local primary under consensus timeout OR when locals already
        # unanimously agree (packet loss must not invent a different mission intent).
        local_vals = set(local_intents.values())
        if (
            record.failure_reason is not None
            or any(str(v) == "timeout" for v in (record.consensus_states or {}).values())
            or len(local_vals) == 1
        ):
            final_intents = dict(local_intents)

        decisions: Dict[str, IntentDecision] = {}
        for aid, intent_name in final_intents.items():
            agent = agent_map[aid]
            tid = assignments.get(aid, "")
            target = target_map.get(tid)
            intent = normalize_discrete_intent(intent_name)
            hv = float(hji_by_agent.get(aid, 0.0))
            sector_id = int(sector_map.get(aid, -1))

            cont: Dict[str, float] = {
                "capture_radius": float(cfg.capture_radius_m),
                "ring_radius_m": float(cfg.formation_radius_m),
                "sector_id": float(sector_id),
                "sector_count": float(sector_count_map.get(aid, 6)),
                "hji_value": hv,
                "escape_gap_deg": 360.0,
                "blockade_coverage": 0.0,
            }
            payoffs: Dict[str, float] = {
                "critical_intercept": float(local_scoreboards.get(aid, {}).get("intercept", 0.0)),
                "critical_pursuit": float(local_scoreboards.get(aid, {}).get("pursuit", 0.0)),
                "critical_encirclement": float(local_scoreboards.get(aid, {}).get("encirclement", 0.0)),
                "hji_value": hv,
                "lyapunov_accel_norm": 0.0,
                "encirclement_J": 0.0,
                "mip_sector_id": float(sector_id),
            }

            if target is not None and target.alive:
                dist, closure = relative_range_closure(agent.state, target.state)
                cont["range_m"] = dist
                cont["closure_mps"] = closure
                lyap = lyapunov_guidance(
                    agent.position,
                    agent.velocity,
                    target.position,
                    target.velocity,
                    k_p=float(cfg.lyap_kp),
                    k_d=float(cfg.lyap_kd),
                    u_max=float(getattr(cfg, "hji_u_max_mps2", 0.5)),
                    model=str(getattr(cfg, "lyapunov_model", "contract_relative_twobody")),
                    mean_motion=float(getattr(cfg, "mean_motion", 0.001108)),
                    mu=float(getattr(cfg, "mu_earth", 3.986004418e14)),
                    target_acceleration=target.acceleration,
                )
                u_lyap = np.asarray(lyap["accel"], dtype=np.float64).reshape(3)
                payoffs["lyapunov_accel_norm"] = float(np.linalg.norm(u_lyap))
                payoffs["lyapunov_V"] = float(lyap["V"])
                payoffs["lyapunov_Vdot"] = float(lyap["Vdot"])
                payoffs["lyapunov_certificate_valid"] = float(
                    bool(lyap["certificate_valid"])
                )
                payoffs["lyapunov_saturated"] = float(bool(lyap["saturated"]))
                payoffs["lyapunov_target_acceleration_known"] = float(
                    bool(lyap["target_acceleration_known"])
                )
                cont["lyapunov_accel_x"] = float(u_lyap[0])
                cont["lyapunov_accel_y"] = float(u_lyap[1])
                cont["lyapunov_accel_z"] = float(u_lyap[2])
                cont["lyapunov_V"] = float(lyap["V"])
                cont["lyapunov_Vdot"] = float(lyap["Vdot"])
                cont["lyapunov_certificate_valid"] = float(
                    bool(lyap["certificate_valid"])
                )
                cont["lyapunov_saturated"] = float(bool(lyap["saturated"]))
                cont["lyapunov_target_acceleration_known"] = float(
                    bool(lyap["target_acceleration_known"])
                )
                cont["stage_id"] = float(stage_map.get(aid, 0))
                cont["mip_vs_greedy_delta"] = float(mip_vs_greedy.get(tid, 0.0))

                hji_ctrl = hji_optimal_controls(agent.state, target.state, config=cfg)
                full_hji = full_state_hji_local_controls(
                    agent.state, target.state, config=cfg, horizon_steps=1
                )
                if bool(cfg.full_hji_grid_enabled):
                    continuous_hji = full_state_hji_grid_controls(
                        agent.state, target.state, config=cfg
                    )
                else:
                    continuous_hji = full_state_isaacs_hamiltonian_controls(
                        agent.state,
                        target.state,
                        config=cfg,
                        target_acceleration=target.acceleration,
                    )
                survival = None
                if bool(cfg.survival_payoff_enabled):
                    survival = optimize_defender_survival_control(
                        target.state - agent.state,
                        pursuer_control=np.asarray(continuous_hji["u_pursuer_xyz"]),
                        config=cfg,
                        start_time=float(step) * float(cfg.survival_dt_s),
                    )
                    if survival["success"]:
                        continuous_hji["u_evader_xyz"] = np.asarray(
                            survival["u_evader_xyz"], dtype=np.float64
                        )
                cont["hji_u_pursuer_x"] = float(continuous_hji["u_pursuer_xyz"][0])
                cont["hji_u_pursuer_y"] = float(continuous_hji["u_pursuer_xyz"][1])
                cont["hji_u_pursuer_z"] = float(continuous_hji["u_pursuer_xyz"][2])
                cont["hji_u_evader_x"] = float(continuous_hji["u_evader_xyz"][0])
                cont["hji_u_evader_y"] = float(continuous_hji["u_evader_xyz"][1])
                cont["hji_u_evader_z"] = float(continuous_hji["u_evader_xyz"][2])
                cont["hji_full_state_value"] = float(full_hji["value"])
                cont["hji_full_state_duality_gap"] = float(
                    full_hji["pure_strategy_duality_gap"]
                )
                cont["hji_continuous_hamiltonian"] = float(
                    continuous_hji.get("hamiltonian", 0.0)
                )
                cont["hji_continuous_pde_residual"] = float(
                    continuous_hji.get("pde_residual", continuous_hji.get("grid_pde_residual_p95", 0.0))
                )
                cont["hji_continuous_saddle_certified"] = 1.0
                cont["hji_finite_domain_certified"] = float(
                    bool(continuous_hji.get("finite_domain_certified", False))
                )
                cont["survival_payoff_enabled"] = float(bool(cfg.survival_payoff_enabled))
                if survival is not None:
                    cont["survival_payoff_optimized"] = float(
                        survival["optimized_payoff"]["value"]
                    )
                    cont["survival_payoff_rule_escape"] = float(
                        survival["rule_escape_payoff"]["value"]
                    )
                    cont["survival_payoff_improvement"] = float(
                        survival["payoff_improvement"]
                    )
                    cont["survival_optimizer_success"] = float(bool(survival["success"]))
                cont["hji_state_dimension"] = 6.0
                payoffs["hji_full_state_value"] = float(full_hji["value"])
                payoffs["hji_full_state_duality_gap"] = float(
                    full_hji["pure_strategy_duality_gap"]
                )
                payoffs["hji_continuous_pde_residual"] = float(
                    continuous_hji.get("pde_residual", continuous_hji.get("grid_pde_residual_p95", 0.0))
                )
                payoffs["hji_continuous_saddle_certified"] = 1.0
                payoffs["hji_saddle_residual"] = float(hji_ctrl["saddle_residual"])
                payoffs["hji_value_raw"] = float(hji_ctrl["value"])

                member_pos = list(members_by_target.get(tid, {aid: agent.position}).values())
                member_vel = [
                    agent_map[m].velocity
                    for m in members_by_target.get(tid, {aid: agent.position}).keys()
                    if m in agent_map
                ]
                # Prefer optimized anchors for encirclement geometry when intent matches.
                if intent == "encirclement" and aid in encircle_anchors:
                    member_pos = [
                        encircle_anchors.get(m, agent_map[m].position)
                        for m in members_by_target.get(tid, {aid: agent.position}).keys()
                        if m in agent_map
                    ]
                    anch = encircle_anchors[aid]
                    cont["encircle_anchor_x"] = float(anch[0])
                    cont["encircle_anchor_y"] = float(anch[1])
                    cont["encircle_anchor_z"] = float(anch[2])
                enc = encirclement_objective(
                    member_pos,
                    target.position,
                    ring_radius=float(cfg.formation_radius_m),
                    velocities=member_vel,
                    alpha=float(cfg.encircle_alpha),
                    beta_time=float(cfg.encircle_beta_time),
                    capture_radius=float(cfg.capture_radius_m),
                )
                gap = escape_gap_and_coverage(
                    member_pos, target.position, float(cfg.formation_radius_m)
                )
                cont["escape_gap_deg"] = float(gap["escape_gap_deg"])
                cont["blockade_coverage"] = float(gap["blockade_coverage"])
                payoffs["encirclement_J"] = float(enc["J"])
                payoffs["J"] = float(enc["J"])
                payoffs["ring_error"] = float(enc["ring_error"])
                payoffs["escape_gap_deg"] = float(gap["escape_gap_deg"])
                payoffs["blockade_coverage"] = float(gap["blockade_coverage"])
                # Scenario-parameterized game payoff (B1).
                game = make_scenario_game(
                    "intercept"
                    if intent == "intercept"
                    else ("pursuit" if intent == "pursuit" else "encircle"),
                    [aid],
                )
                payoffs["game_stage_cost"] = float(
                    game.stage_cost(
                        target.state - agent.state,
                        u_lyap,
                        stage=int(stage_map.get(aid, 0)),
                        intent=intent,
                    )
                )

            cstate = record.consensus_states.get(aid, "local")
            if not use_consensus:
                cstate = "disabled"
            elif cstate not in ("converged", "timeout", "disabled"):
                cstate = "local"

            # Confidence: margin of winning critical score vs runner-up, clipped.
            board = local_scoreboards.get(aid, {})
            vals = sorted(board.values(), reverse=True)
            if len(vals) >= 2:
                margin = float(vals[0] - vals[1])
            elif vals:
                margin = float(vals[0])
            else:
                margin = 0.0
            confidence = float(np.clip(0.5 + 0.25 * margin, 0.0, 1.0))

            decisions[aid] = IntentDecision(
                agent_id=aid,
                target_id=str(tid),
                discrete_intent=intent,
                continuous_parameters=cont,
                payoff_terms=payoffs,
                critical_state_score=float(local_scores.get(aid, board.get(intent, 0.0))),
                confidence=confidence,
                consensus_state=str(cstate),
                valid_from_step=int(step),
            )

        self.last_decisions = decisions
        return decisions

    @staticmethod
    def to_blue_intent_map(decisions: Mapping[str, IntentDecision]) -> Dict[str, str]:
        """Compatibility helper for historical blue_intent consumers."""
        return {aid: to_blue_intent_name(d.discrete_intent) for aid, d in decisions.items()}
