"""Truly distributed preference-coalition consistency auction (contract A3).

Each agent updates using ONLY:
  - its own LocalAuctionState
  - public alive HVT specs
  - inbound neighbor AuctionMessage objects

The router alone holds the communication graph and delivers messages along edges.
Single-agent update functions never receive a shared global assignment table.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .fuel_time import coalition_fuel_time_cost
from .topology import build_comm_graph, is_connected
from .types import (
    AgentSpec,
    AuctionMessage,
    CommConfig,
    HVTSpec,
    LocalAuctionState,
    TaskAssignmentResult,
    TaskLayerConfig,
    WinnerRecord,
)


# ---------------------------------------------------------------------------
# Benefit functions (shared with auction.py public surface)
# ---------------------------------------------------------------------------


def coalition_characteristic_value(
    hvt: HVTSpec,
    members: Sequence[str],
    agents_by_id: Mapping[str, AgentSpec],
    cfg: TaskLayerConfig,
) -> float:
    """A4 preference coalition value with marginal member contributions.

    v(C) = damage_w * η * value * (1 - exp(-cap_sum))
         - transfer - fuel_time - weapon_demand_penalty
         - speed_penalty * ||v_hvt||
    where cap_sum aggregates member combat capabilities (diminishing returns).
    """
    if not hvt.alive:
        return 0.0
    if cfg.utility_model == "contract_literal":
        from .contract_benefit import coalition_terms
        return float(coalition_terms(hvt,members,agents_by_id,cfg)["value"])
    if cfg.utility_model != "legacy_engineering":
        raise ValueError(f"unknown utility model {cfg.utility_model}")
    eta = float(getattr(hvt, "damage_probability", cfg.damage_rate))
    transfer = 0.0
    member_agents: List[AgentSpec] = []
    cap_sum = 0.0
    for aid in members:
        agent = agents_by_id.get(aid)
        if agent is None or not agent.alive:
            continue
        member_agents.append(agent)
        transfer += cfg.transfer_cost_per_km * float(
            np.linalg.norm(agent.position - hvt.position)
        ) / 1000.0
        cap_sum += float(getattr(agent, "combat_capability", 1.0))

    raw_ft, _ = coalition_fuel_time_cost(
        list(agents_by_id.values()),
        [a.agent_id for a in member_agents],
        hvt.position,
        cfg=cfg,
        hvt=hvt,
    )
    fuel_time_pen = float(cfg.fuel_time_scale) * float(raw_ft)
    demand = float(getattr(hvt, "weapon_transfer_demand", hvt.resource_demand))
    demand_pen = float(cfg.weapon_demand_weight) * abs(len(member_agents) - demand)
    demand_pen += float(cfg.demand_penalty) * abs(
        len(member_agents) - int(hvt.resource_demand)
    )
    speed_pen = float(cfg.speed_penalty_per_mps) * float(np.linalg.norm(hvt.velocity))
    # Diminishing capability contribution × target combat difficulty.
    tgt_cap = float(getattr(hvt, "combat_capability", 1.0))
    effective = 1.0 - float(np.exp(-float(cfg.capability_weight) * cap_sum / max(tgt_cap, 1e-6)))
    strike = float(cfg.damage_weight) * eta * float(hvt.value) * effective
    urgency = float(np.clip(float(getattr(hvt, "mission_urgency", 1.0)), 1.0, 3.0))
    return float(urgency * (strike - transfer - fuel_time_pen - demand_pen - speed_pen))


def marginal_contributions(
    hvt: HVTSpec,
    members: Sequence[str],
    agents_by_id: Mapping[str, AgentSpec],
    cfg: TaskLayerConfig,
) -> Dict[str, float]:
    """Member marginal contribution Δ_i = v(C) - v(C\\{i})."""
    members_l = [m for m in members if m in agents_by_id]
    v_full = coalition_characteristic_value(hvt, members_l, agents_by_id, cfg)
    out: Dict[str, float] = {}
    for aid in members_l:
        without = [m for m in members_l if m != aid]
        v_wo = coalition_characteristic_value(hvt, without, agents_by_id, cfg)
        out[aid] = float(v_full - v_wo)
    return out


def individual_utility(
    agent_id: str,
    hvt: HVTSpec,
    assignment_view: Mapping[str, str],
    agents_by_id: Mapping[str, AgentSpec],
    cfg: TaskLayerConfig,
    alive_hvts: Optional[Sequence[HVTSpec]] = None,
) -> float:
    if cfg.utility_model == "contract_literal":
        if alive_hvts is None:
            raise ValueError("contract utility requires the complete alive target set")
        from .contract_benefit import individual_terms
        return float(individual_terms(agent_id,hvt,assignment_view,agents_by_id,cfg,alive_hvts)["utility"])
    members = [a for a, hid in assignment_view.items() if hid == hvt.hvt_id]
    if agent_id not in members:
        members = list(members) + [agent_id]
    n = max(len(members), 1)
    v = coalition_characteristic_value(hvt, members, agents_by_id, cfg)
    return float(v / n)


def _best_hvt_for_agent(
    agent_id: str,
    alive_hvts: Sequence[HVTSpec],
    assignment_view: Mapping[str, str],
    agents_by_id: Mapping[str, AgentSpec],
    cfg: TaskLayerConfig,
) -> Tuple[str, float]:
    best_u = -1e18
    best_hid: Optional[str] = None
    for hvt in sorted(alive_hvts, key=lambda h: h.hvt_id):
        if not hvt.alive:
            continue
        u = individual_utility(agent_id, hvt, assignment_view, agents_by_id, cfg, alive_hvts)
        if best_hid is None or u > best_u + 1e-12:
            best_u = u
            best_hid = hvt.hvt_id
        elif abs(u - best_u) <= 1e-12 and hvt.hvt_id < best_hid:
            best_hid = hvt.hvt_id
    assert best_hid is not None
    return best_hid, float(best_u)


# ---------------------------------------------------------------------------
# Deterministic conflict arbitration
# ---------------------------------------------------------------------------


def arbitration_key(rec: WinnerRecord) -> Tuple:
    """Strict total order: version > bid > switch_count > token > agent_id.

    Higher key wins. ``source_id`` / claim owner is compared via the record
    fields that belong to the claim (version/token/switch of the claim).
    Final tie-break uses ``source_id`` then ``target_id`` for total order.
    """
    return (
        int(rec.version),
        float(rec.bid_value),
        int(rec.switch_count),
        float(rec.random_token),
        str(rec.source_id),
        str(rec.target_id),
    )


def prefers_incoming(existing: Optional[WinnerRecord], incoming: WinnerRecord) -> str:
    """Return 'accept' | 'reject_stale' | 'resolve_conflict'."""
    if existing is None:
        return "accept"
    if int(incoming.version) < int(existing.version):
        return "reject_stale"
    if arbitration_key(incoming) > arbitration_key(existing):
        if int(incoming.version) == int(existing.version):
            return "resolve_conflict"
        return "accept"
    if arbitration_key(incoming) == arbitration_key(existing):
        return "reject_stale"  # identical — no change
    if int(incoming.version) == int(existing.version):
        return "resolve_conflict"  # existing wins conflict
    return "reject_stale"


# ---------------------------------------------------------------------------
# Connected components
# ---------------------------------------------------------------------------


def connected_components(graph: Mapping[str, Tuple[str, ...]]) -> List[List[str]]:
    seen = set()
    comps: List[List[str]] = []
    for start in sorted(graph.keys()):
        if start in seen:
            continue
        q = deque([start])
        seen.add(start)
        comp = [start]
        while q:
            u = q.popleft()
            for v in graph.get(u, ()):
                if v not in seen and v in graph:
                    seen.add(v)
                    q.append(v)
                    comp.append(v)
        comps.append(sorted(comp))
    return comps


def graph_diameter(graph: Mapping[str, Tuple[str, ...]]) -> int:
    """Undirected diameter; 0 if |V|<=1; +inf-like large if disconnected."""
    nodes = sorted(graph.keys())
    if len(nodes) <= 1:
        return 0
    if not is_connected(dict(graph)):
        # Per-component diameter max.
        dmax = 0
        for comp in connected_components(graph):
            sub = {u: tuple(v for v in graph[u] if v in comp) for u in comp}
            dmax = max(dmax, _diameter_connected(sub))
        return dmax
    return _diameter_connected(graph)


def _diameter_connected(graph: Mapping[str, Tuple[str, ...]]) -> int:
    nodes = list(graph.keys())
    if len(nodes) <= 1:
        return 0
    diam = 0
    for s in nodes:
        dist = {s: 0}
        q = deque([s])
        while q:
            u = q.popleft()
            for v in graph.get(u, ()):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        if dist:
            diam = max(diam, max(dist.values()))
    return int(diam)


# ---------------------------------------------------------------------------
# Local agent update (NO global assignment access)
# ---------------------------------------------------------------------------


@dataclass
class AgentUpdateStats:
    stale_rejected: int = 0
    conflicts: int = 0
    view_changes: int = 0
    assignment_changed: bool = False
    multi_hop_applied: int = 0
    outbound: List[AuctionMessage] = field(default_factory=list)


def apply_message_to_state(
    state: LocalAuctionState,
    msg: AuctionMessage,
    *,
    hop_from_non_origin: bool = False,
) -> Tuple[bool, str]:
    """Merge one message into local winner/assignment tables.

    Returns (changed, reason) where reason in
    accept|reject_stale|resolve_conflict_keep|resolve_conflict_take.
    """
    existing = state.local_winner_table.get(msg.bidder_id)
    incoming = WinnerRecord(
        target_id=str(msg.target_id),
        bid_value=float(msg.bid_value),
        version=int(msg.version),
        switch_count=int(msg.switch_count),
        random_token=float(msg.random_token),
        source_id=str(msg.bidder_id),
    )
    decision = prefers_incoming(existing, incoming)
    if decision == "reject_stale":
        return False, "reject_stale"
    if decision == "resolve_conflict":
        if existing is not None and arbitration_key(incoming) <= arbitration_key(existing):
            return False, "resolve_conflict_keep"
        # else take incoming
        reason = "resolve_conflict_take"
    else:
        reason = "accept"

    prev_tgt = state.local_assignment_view.get(msg.bidder_id)
    state.local_winner_table[msg.bidder_id] = incoming
    state.local_assignment_view[msg.bidder_id] = incoming.target_id
    state.local_bid_table[msg.bidder_id] = incoming.bid_value
    state.last_received_round = max(state.last_received_round, int(msg.round_id))
    state.pending_new_message = True
    changed = prev_tgt != incoming.target_id or existing is None
    if hop_from_non_origin and msg.bidder_id != msg.sender_id:
        pass  # counted by caller
    return changed, reason


def agent_update(
    state: LocalAuctionState,
    inbound: Sequence[AuctionMessage],
    *,
    agent: AgentSpec,
    alive_hvts: Sequence[HVTSpec],
    agents_by_id: Mapping[str, AgentSpec],
    neighbor_ids: Sequence[str],
    round_id: int,
    cfg: TaskLayerConfig,
    rng: np.random.Generator,
) -> AgentUpdateStats:
    """Single-agent distributed update.

    Forbidden: reading any shared global assignment / other agents' internals.
    Only ``state``, ``inbound``, public HVT list, and own ``agent`` spec.
    """
    stats = AgentUpdateStats()
    if not agent.alive:
        return stats
    if not any(h.alive for h in alive_hvts):
        return stats

    # 1) Ingest neighbor messages (including multi-hop relays).
    for msg in inbound:
        if msg.receiver_id not in ("*", state.agent_id):
            if msg.receiver_id != state.agent_id:
                continue
        hop = msg.bidder_id != msg.sender_id
        changed, reason = apply_message_to_state(state, msg, hop_from_non_origin=hop)
        if reason == "reject_stale":
            stats.stale_rejected += 1
        elif reason.startswith("resolve_conflict"):
            stats.conflicts += 1
            if reason == "resolve_conflict_take" and changed:
                stats.view_changes += 1
                if hop:
                    stats.multi_hop_applied += 1
        elif changed:
            stats.view_changes += 1
            if hop:
                stats.multi_hop_applied += 1

    # Ensure self is present in the view.
    if state.agent_id not in state.local_assignment_view:
        # Warm start: nearest alive HVT (deterministic).
        hid = min(
            (h for h in alive_hvts if h.alive),
            key=lambda h: (
                float(np.linalg.norm(agent.position - h.position)),
                h.hvt_id,
            ),
        ).hvt_id
        state.local_assignment_view[state.agent_id] = hid
        state.version = 0
        state.random_token = float(rng.random())
        state.local_winner_table[state.agent_id] = WinnerRecord(
            target_id=hid,
            bid_value=0.0,
            version=0,
            switch_count=0,
            random_token=state.random_token,
            source_id=state.agent_id,
        )

    # 2) Best response on *local* assignment view only.
    # Stagger activation so agents do not thrash under simultaneous BR:
    # agent i updates assignment only when round_id % n_agents == index(i).
    # Other rounds only ingest/gossip (still fully local).
    alive_list = [h for h in alive_hvts if h.alive]
    n_agents = max(1, len(agents_by_id))
    agent_index = sorted(agents_by_id.keys()).index(state.agent_id)
    may_reassign = (int(round_id) % n_agents) == agent_index

    prev = state.local_assignment_view.get(state.agent_id)
    best_hid, best_u = _best_hvt_for_agent(
        state.agent_id,
        alive_list,
        state.local_assignment_view,
        agents_by_id,
        cfg,
    )
    if may_reassign:
        u_cur = 0.0
        prev_alive = prev is not None and any(h.hvt_id == prev for h in alive_list)
        if prev_alive:
            cur_h = next(h for h in alive_list if h.hvt_id == prev)
            u_cur = individual_utility(
                state.agent_id, cur_h, state.local_assignment_view, agents_by_id, cfg, alive_list
            )
        must_leave = prev is not None and not prev_alive
        improved = prev != best_hid and best_u > u_cur + float(cfg.unilateral_gain_tol)
        if must_leave or improved:
            if must_leave and prev == best_hid:
                # Force pick any alive HVT.
                best_hid, best_u = _best_hvt_for_agent(
                    state.agent_id,
                    alive_list,
                    {k: v for k, v in state.local_assignment_view.items() if k != state.agent_id},
                    agents_by_id,
                    cfg,
                )
            state.switch_count += 1
            state.version += 1
            state.random_token = float(rng.random())
            state.local_assignment_view[state.agent_id] = best_hid
            stats.assignment_changed = True
            stats.view_changes += 1
            state.local_bid_table[state.agent_id] = best_u
            state.local_winner_table[state.agent_id] = WinnerRecord(
                target_id=best_hid,
                bid_value=best_u,
                version=int(state.version),
                switch_count=int(state.switch_count),
                random_token=float(state.random_token),
                source_id=state.agent_id,
            )
    # Non-activation rounds: keep published WinnerRecord as-is (no bid flicker).

    # Ensure published claim exists.
    if state.agent_id not in state.local_winner_table:
        hid = state.local_assignment_view[state.agent_id]
        state.local_winner_table[state.agent_id] = WinnerRecord(
            target_id=hid,
            bid_value=float(state.local_bid_table.get(state.agent_id, 0.0)),
            version=int(state.version),
            switch_count=int(state.switch_count),
            random_token=float(state.random_token),
            source_id=state.agent_id,
        )
        state.local_bid_table[state.agent_id] = float(
            state.local_winner_table[state.agent_id].bid_value
        )

    if stats.assignment_changed or state.pending_new_message:
        state.stable_streak = 0
        state.convergence_state = "running"
    else:
        state.stable_streak += 1

    state.pending_new_message = False

    # 3) Gossip: send own claim + all known winner records to neighbors.
    for nb in neighbor_ids:
        for bidder, rec in state.local_winner_table.items():
            stats.outbound.append(
                AuctionMessage(
                    sender_id=state.agent_id,
                    receiver_id=nb,
                    round_id=int(round_id),
                    target_id=rec.target_id,
                    bidder_id=bidder,
                    bid_value=float(rec.bid_value),
                    winner_id=bidder,
                    version=int(rec.version),
                    switch_count=int(rec.switch_count),
                    random_token=float(rec.random_token),
                )
            )
    return stats


def max_unilateral_gain_for_view(
    agent_id: str,
    assignment_view: Mapping[str, str],
    alive_hvts: Sequence[HVTSpec],
    agents_by_id: Mapping[str, AgentSpec],
    cfg: TaskLayerConfig,
) -> float:
    current = assignment_view.get(agent_id)
    if current is None:
        return 0.0
    hvts_by = {h.hvt_id: h for h in alive_hvts if h.alive}
    if current not in hvts_by:
        return float("inf")
    u_cur = individual_utility(
        agent_id, hvts_by[current], assignment_view, agents_by_id, cfg, alive_hvts
    )
    best_gain = 0.0
    for hid, hvt in hvts_by.items():
        if hid == current:
            continue
        trial = dict(assignment_view)
        trial[agent_id] = hid
        u_new = individual_utility(agent_id, hvt, trial, agents_by_id, cfg, alive_hvts)
        best_gain = max(best_gain, float(u_new - u_cur))
    return float(best_gain)


# ---------------------------------------------------------------------------
# Message router + multi-round solver
# ---------------------------------------------------------------------------


@dataclass
class DistributedAuctionDiagnostics:
    message_rounds: int = 0
    messages_sent: int = 0
    messages_received: int = 0
    stale_messages_rejected: int = 0
    conflict_resolutions: int = 0
    multi_hop_deliveries: int = 0
    local_view_changes: int = 0
    assignment_changes: int = 0
    hop_trace: List[Dict[str, object]] = field(default_factory=list)
    message_trace: List[Dict[str, object]] = field(default_factory=list)


def run_distributed_preference_auction(
    agents: Sequence[AgentSpec],
    hvts: Sequence[HVTSpec],
    *,
    cfg: Optional[TaskLayerConfig] = None,
    comm: Optional[CommConfig] = None,
    include_baselines: bool = True,
) -> TaskAssignmentResult:
    """Default contract auction: distributed neighbor-message consistency."""
    cfg = cfg or TaskLayerConfig()
    comm = comm or CommConfig()
    alive_agents = sorted([a for a in agents if a.alive], key=lambda a: a.agent_id)
    alive_hvts = sorted([h for h in hvts if h.alive], key=lambda h: h.hvt_id)
    agent_ids = [a.agent_id for a in alive_agents]
    agents_by_id = {a.agent_id: a for a in alive_agents}

    graph = build_comm_graph(
        alive_agents,
        mode=comm.mode,
        radius_m=comm.radius_m,
        expand_radius=bool(comm.expand_radius),
    )

    empty = TaskAssignmentResult(
        communication_graph=graph,
        converged=True,
        global_converged=True,
        convergence_reason="empty",
        baseline_comparisons={} if include_baselines else None,
    )
    if not agent_ids:
        return empty
    if not alive_hvts:
        return TaskAssignmentResult(
            assignment={},
            communication_graph=graph,
            converged=True,
            global_converged=is_connected(graph),
            convergence_reason="no_alive_hvt",
            baseline_comparisons={} if include_baselines else None,
        )

    rng = np.random.default_rng(int(cfg.seed))
    # Per-agent independent RNG streams derived from master seed (deterministic).
    agent_rngs = {
        aid: np.random.default_rng(int(cfg.seed) * 1_000_003 + i)
        for i, aid in enumerate(agent_ids)
    }

    states: Dict[str, LocalAuctionState] = {
        aid: LocalAuctionState(agent_id=aid) for aid in agent_ids
    }
    diag = DistributedAuctionDiagnostics()

    # Seed each agent with nearest-HVT self claim (local only).
    for agent in alive_agents:
        st = states[agent.agent_id]
        hid = min(
            alive_hvts,
            key=lambda h: (
                float(np.linalg.norm(agent.position - h.position)),
                h.hvt_id,
            ),
        ).hvt_id
        st.random_token = float(agent_rngs[agent.agent_id].random())
        st.local_assignment_view[agent.agent_id] = hid
        st.local_winner_table[agent.agent_id] = WinnerRecord(
            target_id=hid,
            bid_value=0.0,
            version=0,
            switch_count=0,
            random_token=st.random_token,
            source_id=agent.agent_id,
        )
        st.local_bid_table[agent.agent_id] = 0.0

    diameter = graph_diameter(graph)
    n = max(1, len(agent_ids))
    # Gossip diameter + staggered BR (one agent / round) + settling.
    max_iters = max(
        int(cfg.max_auction_iters),
        diameter + n * (int(cfg.max_auction_iters) + 2) + int(cfg.stable_rounds_required) + 5,
    )
    inboxes: Dict[str, List[AuctionMessage]] = {aid: [] for aid in agent_ids}

    # Trace first multi-hop delivery of a claim across a 2-hop path if present.
    first_ids = agent_ids[:3] if len(agent_ids) >= 3 else agent_ids

    for round_id in range(max_iters):
        diag.message_rounds = round_id + 1
        outbound_all: List[AuctionMessage] = []
        any_assign_change = False
        any_view_change = False

        # Deterministic agent order.
        for aid in agent_ids:
            st = states[aid]
            inbound = list(inboxes[aid])
            diag.messages_received += len(inbound)
            inboxes[aid] = []
            stats = agent_update(
                st,
                inbound,
                agent=agents_by_id[aid],
                alive_hvts=alive_hvts,
                agents_by_id=agents_by_id,
                neighbor_ids=list(graph.get(aid, ())),
                round_id=round_id,
                cfg=cfg,
                rng=agent_rngs[aid],
            )
            diag.stale_messages_rejected += stats.stale_rejected
            diag.conflict_resolutions += stats.conflicts
            diag.multi_hop_deliveries += stats.multi_hop_applied
            diag.local_view_changes += stats.view_changes
            if stats.assignment_changed:
                diag.assignment_changes += 1
                any_assign_change = True
            if stats.view_changes:
                any_view_change = True
            outbound_all.extend(stats.outbound)

            # Hop-trace: record when agent learns a non-neighbor origin claim.
            for msg in inbound:
                if msg.bidder_id != msg.sender_id and msg.bidder_id != aid:
                    if msg.bidder_id in first_ids or aid in first_ids:
                        diag.hop_trace.append(
                            {
                                "round": round_id,
                                "receiver": aid,
                                "sender": msg.sender_id,
                                "origin_bidder": msg.bidder_id,
                                "target_id": msg.target_id,
                                "version": msg.version,
                            }
                        )

        # Sort inboxes for determinism regardless of send order — after route.
        # Convergence is evaluated *before* routing (inboxes drained).
        comps = connected_components(graph)
        component_flags: Dict[str, bool] = {}
        all_comps_ok = True
        for comp in comps:
            ok = _component_converged(comp, states, alive_hvts, agents_by_id, cfg)
            for u in comp:
                component_flags[u] = ok
            if not ok:
                all_comps_ok = False

        graph_connected = is_connected(graph)
        local_stable = all(
            states[aid].stable_streak >= int(cfg.stable_rounds_required)
            for aid in agent_ids
        )
        # Inboxes are empty here (just processed); pending only if agents flagged new info.
        no_unprocessed_flag = all(not states[aid].pending_new_message for aid in agent_ids)

        if local_stable and all_comps_ok and no_unprocessed_flag and not any_assign_change:
            global_ok = bool(graph_connected and all_comps_ok)
            reason = (
                "component_and_local_stable"
                if global_ok
                else "components_stable_graph_disconnected"
            )
            return _finalize(
                states,
                alive_agents,
                alive_hvts,
                agents_by_id,
                cfg,
                graph=graph,
                diag=diag,
                component_flags=component_flags,
                global_converged=global_ok,
                converged=global_ok,
                reason=reason,
                include_baselines=include_baselines,
            )

        # Route: only along declared edges (for next round).
        for msg in outbound_all:
            nb = msg.receiver_id
            if nb not in graph.get(msg.sender_id, ()):
                continue
            if nb not in inboxes:
                continue
            inboxes[nb].append(msg)
            diag.messages_sent += 1
            diag.message_trace.append(
                {
                    "round": int(round_id),
                    "sender": msg.sender_id,
                    "receiver": msg.receiver_id,
                    "origin_bidder": msg.bidder_id,
                    "target_id": msg.target_id,
                    "bid_value": float(msg.bid_value),
                    "version": int(msg.version),
                    "switch_count": int(msg.switch_count),
                    "random_token": float(msg.random_token),
                }
            )

        for aid in agent_ids:
            inboxes[aid].sort(
                key=lambda m: (
                    m.bidder_id,
                    m.version,
                    m.bid_value,
                    m.switch_count,
                    m.random_token,
                    m.sender_id,
                    m.target_id,
                )
            )

        _ = any_view_change

    # Timeout
    comps = connected_components(graph)
    component_flags = {}
    for comp in comps:
        ok = _component_converged(comp, states, alive_hvts, agents_by_id, cfg)
        for u in comp:
            component_flags[u] = ok
    global_ok = bool(is_connected(graph) and all(component_flags.values()))
    return _finalize(
        states,
        alive_agents,
        alive_hvts,
        agents_by_id,
        cfg,
        graph=graph,
        diag=diag,
        component_flags=component_flags,
        global_converged=False,
        converged=False,
        reason="timeout",
        include_baselines=include_baselines,
    )


def _component_converged(
    comp: Sequence[str],
    states: Mapping[str, LocalAuctionState],
    alive_hvts: Sequence[HVTSpec],
    agents_by_id: Mapping[str, AgentSpec],
    cfg: TaskLayerConfig,
) -> bool:
    """Consistent assignment view on ``comp`` + local stability + no unilateral gain."""
    if not comp:
        return True
    # All members must know every component member's assignment and agree.
    views = []
    for aid in comp:
        st = states[aid]
        if st.stable_streak < int(cfg.stable_rounds_required):
            return False
        # Projection of view onto component.
        proj = {u: st.local_assignment_view.get(u) for u in comp}
        if any(v is None for v in proj.values()):
            return False
        views.append(proj)
    ref = views[0]
    for proj in views[1:]:
        if proj != ref:
            return False

    # Unilateral stability under the agreed component view (plus own extras ignored).
    agreed = {u: ref[u] for u in comp}  # type: ignore[index]
    for aid in comp:
        gain = max_unilateral_gain_for_view(
            aid, agreed, alive_hvts, agents_by_id, cfg
        )
        if gain > float(cfg.unilateral_gain_tol):
            return False
    return True


def _baseline_benefits(
    agents: Sequence[AgentSpec],
    hvts: Sequence[HVTSpec],
    cfg: TaskLayerConfig,
) -> Dict[str, Dict[str, float]]:
    alive_agents = sorted([a for a in agents if a.alive], key=lambda a: a.agent_id)
    alive_hvts = sorted([h for h in hvts if h.alive], key=lambda h: h.hvt_id)
    if not alive_agents or not alive_hvts:
        return {
            "nearest_target": {"total_benefit": 0.0},
            "round_robin": {"total_benefit": 0.0},
        }
    agents_by_id = {a.agent_id: a for a in alive_agents}

    def _total(assignment: Mapping[str, str]) -> float:
        total = 0.0
        for hvt in alive_hvts:
            members = [a for a, h in assignment.items() if h == hvt.hvt_id]
            total += coalition_characteristic_value(hvt, members, agents_by_id, cfg)
        return float(total)

    nearest = {
        a.agent_id: min(
            alive_hvts,
            key=lambda h: (float(np.linalg.norm(a.position - h.position)), h.hvt_id),
        ).hvt_id
        for a in alive_agents
    }
    robin = {
        a.agent_id: alive_hvts[i % len(alive_hvts)].hvt_id
        for i, a in enumerate(alive_agents)
    }
    return {
        "nearest_target": {"total_benefit": _total(nearest)},
        "round_robin": {"total_benefit": _total(robin)},
    }


def _finalize(
    states: Mapping[str, LocalAuctionState],
    alive_agents: Sequence[AgentSpec],
    alive_hvts: Sequence[HVTSpec],
    agents_by_id: Mapping[str, AgentSpec],
    cfg: TaskLayerConfig,
    *,
    graph: Dict[str, Tuple[str, ...]],
    diag: DistributedAuctionDiagnostics,
    component_flags: Mapping[str, bool],
    global_converged: bool,
    converged: bool,
    reason: str,
    include_baselines: bool,
) -> TaskAssignmentResult:
    assignment = {
        aid: states[aid].local_assignment_view[aid]
        for aid in states
        if aid in states[aid].local_assignment_view
    }
    # Guarantee coverage.
    hvt_ids = [h.hvt_id for h in alive_hvts]
    for aid in states:
        if assignment.get(aid) not in set(hvt_ids):
            assignment[aid] = hvt_ids[0]

    coalitions: Dict[str, List[str]] = {h.hvt_id: [] for h in alive_hvts}
    for aid, hid in assignment.items():
        coalitions.setdefault(hid, []).append(aid)
    for hid in coalitions:
        coalitions[hid] = sorted(coalitions[hid])

    hvts_by_id = {h.hvt_id: h for h in alive_hvts}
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

    marginals: Dict[str, Dict[str, float]] = {}
    for hid, members in coalitions.items():
        hvt = hvts_by_id.get(hid)
        if hvt is None:
            continue
        marginals[hid] = marginal_contributions(hvt, members, agents_by_id, cfg)

    individual_utilities = {
        aid: individual_utility(
            aid, hvts_by_id[hid], assignment, agents_by_id, cfg, list(hvts_by_id.values())
        )
        for aid, hid in assignment.items()
        if hid in hvts_by_id
    }
    nonpositive = (
        sorted(aid for aid, utility in individual_utilities.items()
               if not np.isfinite(utility) or utility <= 0.0)
        if cfg.utility_model == "contract_literal" else []
    )
    preference_feasible = len(nonpositive) == 0
    if not preference_feasible:
        # The text requests both full coverage and strictly positive bids.
        # Keep coverage for the business interface, but revoke the preference
        # equilibrium claim and identify each engineering override explicitly.
        converged = False
        global_converged = False
        reason = "nonpositive_preference_utility_coverage_override"

    max_gain = 0.0
    for aid in assignment:
        max_gain = max(
            max_gain,
            max_unilateral_gain_for_view(
                aid, assignment, alive_hvts, agents_by_id, cfg
            ),
        )

    # Component-level convergence map keyed by component representative.
    comps = connected_components(graph)
    component_convergence: Dict[str, bool] = {}
    for comp in comps:
        key = "+".join(comp)
        component_convergence[key] = all(component_flags.get(u, False) for u in comp)

    local_views = {
        aid: dict(states[aid].local_assignment_view) for aid in states
    }

    baselines = (
        _baseline_benefits(alive_agents, alive_hvts, cfg) if include_baselines else None
    )

    return TaskAssignmentResult(
        assignment=dict(assignment),
        coalitions=coalitions,
        coalition_values=coalition_values,
        individual_utilities=individual_utilities,
        auction_rounds=int(diag.message_rounds),
        switch_counts={aid: int(states[aid].switch_count) for aid in states},
        random_tokens={aid: float(states[aid].random_token) for aid in states},
        converged=bool(converged),
        communication_graph={k: tuple(v) for k, v in graph.items()},
        demand_mismatch=demand_mismatch,
        total_benefit=float(sum(coalition_values.values())),
        baseline_comparisons=baselines,
        message_rounds=int(diag.message_rounds),
        messages_sent=int(diag.messages_sent),
        messages_received=int(diag.messages_received),
        stale_messages_rejected=int(diag.stale_messages_rejected),
        conflict_resolutions=int(diag.conflict_resolutions),
        multi_hop_deliveries=int(diag.multi_hop_deliveries),
        local_view_changes=int(diag.local_view_changes),
        assignment_changes=int(diag.assignment_changes),
        global_converged=bool(global_converged),
        component_convergence=component_convergence,
        max_unilateral_gain=float(max_gain),
        convergence_reason=str(reason),
        local_views=local_views,
        hop_trace=list(diag.hop_trace),
        marginal_contributions=marginals,
        assignment_origin=(
            "distributed_preference_auction" if preference_feasible
            else "engineering_override"
        ),
        pre_intervention_assignment={
            aid: hid for aid, hid in assignment.items() if aid not in nonpositive
        } if not preference_feasible else {},
        intervention_changes=len(nonpositive),
        preference_feasible=preference_feasible,
        nonpositive_preference_agents=nonpositive,
        message_trace=list(diag.message_trace),
    )
