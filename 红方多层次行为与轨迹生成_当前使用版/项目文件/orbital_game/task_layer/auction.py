"""Preference coalition auction public API.

Default solver is the **distributed** consistency auction
(``distributed_auction.run_distributed_preference_auction``).

``run_centralized_oracle_auction`` is retained only as a non-default oracle
baseline (sequential best response with a shared global table) for comparison.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .distributed_auction import (
    coalition_characteristic_value,
    individual_utility as _individual_utility_view,
    run_distributed_preference_auction,
)
from .topology import build_comm_graph
from .types import (
    AgentSpec,
    CommConfig,
    HVTSpec,
    TaskAssignmentResult,
    TaskLayerConfig,
)


def individual_utility(
    agent_id: str,
    hvt: HVTSpec,
    assignment: Mapping[str, str],
    agents_by_id: Mapping[str, AgentSpec],
    hvts_by_id: Mapping[str, HVTSpec] | None = None,
    cfg: TaskLayerConfig | None = None,
) -> float:
    """u_i(C_j). ``hvts_by_id`` kept for backward-compatible call sites."""
    if cfg is None:
        cfg = TaskLayerConfig()
    return _individual_utility_view(agent_id, hvt, assignment, agents_by_id, cfg,
        list(hvts_by_id.values()) if hvts_by_id is not None else None)


def _alive_agents(agents: Sequence[AgentSpec]) -> List[AgentSpec]:
    return [a for a in agents if a.alive]


def _alive_hvts(hvts: Sequence[HVTSpec]) -> List[HVTSpec]:
    return [h for h in hvts if h.alive]


def _build_result(
    assignment: Dict[str, str],
    agents: Sequence[AgentSpec],
    hvts: Sequence[HVTSpec],
    cfg: TaskLayerConfig,
    *,
    auction_rounds: int,
    switch_counts: Dict[str, int],
    random_tokens: Dict[str, float],
    converged: bool,
    communication_graph: Dict[str, Tuple[str, ...]],
    include_baselines: bool,
    **extra,
) -> TaskAssignmentResult:
    agents_by_id = {a.agent_id: a for a in agents if a.alive}
    hvts_by_id = {h.hvt_id: h for h in hvts if h.alive}
    coalitions: Dict[str, List[str]] = {hid: [] for hid in hvts_by_id}
    for aid, hid in assignment.items():
        coalitions.setdefault(hid, []).append(aid)
    for hid in coalitions:
        coalitions[hid] = sorted(coalitions[hid])

    coalition_values: Dict[str, float] = {}
    demand_mismatch: Dict[str, float] = {}
    for hid, members in coalitions.items():
        hvt = hvts_by_id.get(hid)
        if hvt is None:
            coalition_values[hid] = 0.0
            demand_mismatch[hid] = float(len(members))
            continue
        coalition_values[hid] = coalition_characteristic_value(
            hvt, members, agents_by_id, cfg
        )
        demand_mismatch[hid] = float(abs(len(members) - int(hvt.resource_demand)))

    individual_utilities: Dict[str, float] = {}
    for aid, hid in assignment.items():
        hvt = hvts_by_id.get(hid)
        if hvt is None:
            individual_utilities[aid] = 0.0
            continue
        individual_utilities[aid] = individual_utility(
            aid, hvt, assignment, agents_by_id, hvts_by_id, cfg
        )

    total_benefit = float(sum(coalition_values.values()))
    baselines = compare_baselines(agents, hvts, cfg) if include_baselines else None

    return TaskAssignmentResult(
        assignment=dict(assignment),
        coalitions=coalitions,
        coalition_values=coalition_values,
        individual_utilities=individual_utilities,
        auction_rounds=int(auction_rounds),
        switch_counts=dict(switch_counts),
        random_tokens=dict(random_tokens),
        converged=bool(converged),
        communication_graph={k: tuple(v) for k, v in communication_graph.items()},
        demand_mismatch=demand_mismatch,
        total_benefit=total_benefit,
        baseline_comparisons=baselines,
        global_converged=bool(extra.get("global_converged", converged)),
        convergence_reason=str(extra.get("convergence_reason", "")),
        message_rounds=int(extra.get("message_rounds", auction_rounds)),
        messages_sent=int(extra.get("messages_sent", 0)),
        messages_received=int(extra.get("messages_received", 0)),
        stale_messages_rejected=int(extra.get("stale_messages_rejected", 0)),
        conflict_resolutions=int(extra.get("conflict_resolutions", 0)),
        multi_hop_deliveries=int(extra.get("multi_hop_deliveries", 0)),
        local_view_changes=int(extra.get("local_view_changes", 0)),
        assignment_changes=int(extra.get("assignment_changes", 0)),
        component_convergence=dict(extra.get("component_convergence") or {}),
        max_unilateral_gain=float(extra.get("max_unilateral_gain", 0.0)),
        local_views=dict(extra.get("local_views") or {}),
        hop_trace=list(extra.get("hop_trace") or []),
    )


def run_preference_auction(
    agents: Sequence[AgentSpec],
    hvts: Sequence[HVTSpec],
    *,
    cfg: Optional[TaskLayerConfig] = None,
    comm: Optional[CommConfig] = None,
    include_baselines: bool = True,
) -> TaskAssignmentResult:
    """Distributed preference coalition consistency auction (contract A3 default)."""
    return run_distributed_preference_auction(
        agents,
        hvts,
        cfg=cfg,
        comm=comm,
        include_baselines=include_baselines,
    )


def run_centralized_oracle_auction(
    agents: Sequence[AgentSpec],
    hvts: Sequence[HVTSpec],
    *,
    cfg: Optional[TaskLayerConfig] = None,
    comm: Optional[CommConfig] = None,
    include_baselines: bool = True,
) -> TaskAssignmentResult:
    """Non-default oracle: sequential best response with a shared global table.

    Kept for ablation only — must NOT be used as the contract default path.
    """
    cfg = cfg or TaskLayerConfig()
    comm = comm or CommConfig()
    alive_agents = _alive_agents(agents)
    alive_hvts = _alive_hvts(hvts)
    agent_ids = sorted(a.agent_id for a in alive_agents)
    hvt_ids = sorted(h.hvt_id for h in alive_hvts)

    graph = build_comm_graph(
        alive_agents,
        mode=comm.mode,
        radius_m=comm.radius_m,
        expand_radius=bool(comm.expand_radius),
    )

    if not agent_ids:
        return TaskAssignmentResult(
            communication_graph=graph,
            converged=True,
            global_converged=True,
            convergence_reason="empty_oracle",
            baseline_comparisons={} if include_baselines else None,
        )
    if not hvt_ids:
        return TaskAssignmentResult(
            assignment={},
            communication_graph=graph,
            converged=True,
            global_converged=True,
            convergence_reason="no_hvt_oracle",
            baseline_comparisons={} if include_baselines else None,
        )

    agents_by_id = {a.agent_id: a for a in alive_agents}
    hvts_by_id = {h.hvt_id: h for h in alive_hvts}
    rng = np.random.default_rng(int(cfg.seed))

    assignment: Dict[str, str] = {}
    for aid in agent_ids:
        agent = agents_by_id[aid]
        assignment[aid] = min(
            hvt_ids,
            key=lambda hid: (
                float(np.linalg.norm(agent.position - hvts_by_id[hid].position)),
                hid,
            ),
        )

    switch_counts: Dict[str, int] = {aid: 0 for aid in agent_ids}
    tokens: Dict[str, float] = {aid: float(rng.random()) for aid in agent_ids}
    converged = False
    rounds = 0

    for it in range(int(cfg.max_auction_iters)):
        rounds = it + 1
        changed = False
        for aid in agent_ids:
            best_u = -1e18
            best_hid = assignment[aid]
            for hid in hvt_ids:
                u = individual_utility(
                    aid, hvts_by_id[hid], assignment, agents_by_id, hvts_by_id, cfg
                )
                if u > best_u + 1e-12 or (abs(u - best_u) <= 1e-12 and hid < best_hid):
                    best_u = u
                    best_hid = hid
            if assignment.get(aid) != best_hid:
                switch_counts[aid] += 1
                tokens[aid] = float(rng.random())
                changed = True
            assignment[aid] = best_hid
        if not changed:
            converged = True
            break

    return _build_result(
        assignment,
        alive_agents,
        alive_hvts,
        cfg,
        auction_rounds=rounds,
        switch_counts=switch_counts,
        random_tokens=tokens,
        converged=converged,
        communication_graph=graph,
        include_baselines=include_baselines,
        global_converged=converged,
        convergence_reason="centralized_oracle",
        message_rounds=rounds,
    )


def _assignment_total_benefit(
    assignment: Mapping[str, str],
    agents: Sequence[AgentSpec],
    hvts: Sequence[HVTSpec],
    cfg: TaskLayerConfig,
) -> float:
    agents_by_id = {a.agent_id: a for a in agents if a.alive}
    hvts_by_id = {h.hvt_id: h for h in hvts if h.alive}
    total = 0.0
    for hid, hvt in hvts_by_id.items():
        members = [a for a, h in assignment.items() if h == hid]
        total += coalition_characteristic_value(hvt, members, agents_by_id, cfg)
    return float(total)


def compare_baselines(
    agents: Sequence[AgentSpec],
    hvts: Sequence[HVTSpec],
    cfg: Optional[TaskLayerConfig] = None,
) -> Dict[str, Dict[str, float]]:
    cfg = cfg or TaskLayerConfig()
    alive_agents = sorted(_alive_agents(agents), key=lambda a: a.agent_id)
    alive_hvts = sorted(_alive_hvts(hvts), key=lambda h: h.hvt_id)
    if not alive_agents or not alive_hvts:
        return {
            "nearest_target": {"total_benefit": 0.0},
            "round_robin": {"total_benefit": 0.0},
        }

    nearest: Dict[str, str] = {}
    for agent in alive_agents:
        nearest[agent.agent_id] = min(
            alive_hvts,
            key=lambda h: (
                float(np.linalg.norm(agent.position - h.position)),
                h.hvt_id,
            ),
        ).hvt_id

    robin: Dict[str, str] = {}
    for i, agent in enumerate(alive_agents):
        robin[agent.agent_id] = alive_hvts[i % len(alive_hvts)].hvt_id

    return {
        "nearest_target": {
            "total_benefit": _assignment_total_benefit(
                nearest, alive_agents, alive_hvts, cfg
            ),
        },
        "round_robin": {
            "total_benefit": _assignment_total_benefit(
                robin, alive_agents, alive_hvts, cfg
            ),
        },
    }


def run_consistent_auction(
    agents: Sequence[AgentSpec],
    hvts: Sequence[HVTSpec],
    **kwargs,
) -> TaskAssignmentResult:
    return run_preference_auction(agents, hvts, **kwargs)
