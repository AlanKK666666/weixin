"""Distributed intent consensus on a real adjacency graph (neighbors only)."""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .types import ConsensusRecord, DecisionLayerConfig, normalize_discrete_intent


def _neighbor_majority(
    agent_id: str,
    beliefs: Mapping[str, str],
    neighbors: Sequence[str],
) -> str:
    """Majority over {self} ∪ {neighbors that have a belief}. No global pool."""
    votes = [beliefs[agent_id]]
    for nb in neighbors:
        if nb in beliefs:
            votes.append(beliefs[nb])
    counts: Dict[str, int] = {}
    for v in votes:
        counts[v] = counts.get(v, 0) + 1
    # Tie-break: higher count, then lexicographically larger intent name.
    return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]


def run_distributed_consensus(
    local_intents: Mapping[str, str],
    comm_graph: Mapping[str, Sequence[str]],
    *,
    enabled: bool = True,
    max_rounds: int = 8,
    timeout_rounds: Optional[int] = None,
    stable_window: int = 2,
    drop_prob: float = 0.0,
    delay_rounds: int = 0,
    seed: int = 0,
) -> ConsensusRecord:
    """
    Neighbor-only iterative consensus with stable-window convergence.

    Converges only when coalition/component beliefs are identical **and** remain
    unchanged for ``stable_window`` consecutive rounds (not merely "no change
    this round"). Supports optional Bernoulli drop and delayed neighbor views.
    """
    import numpy as np

    local_norm = {aid: normalize_discrete_intent(v) for aid, v in local_intents.items()}
    record = ConsensusRecord(
        local_intents=dict(local_norm),
        message_rounds=0,
        final_consensus=dict(local_norm),
        failure_reason=None,
        mode="enabled" if enabled else "disabled",
        consensus_states={},
        belief_history=[dict(local_norm)],
    )

    if not enabled:
        record.consensus_states = {aid: "disabled" for aid in local_norm}
        record.mode = "disabled"
        return record

    timeout_at = int(timeout_rounds if timeout_rounds is not None else max_rounds)
    beliefs: Dict[str, str] = dict(local_norm)
    graph: Dict[str, Tuple[str, ...]] = {}
    for aid in local_norm:
        nbs = tuple(
            str(n) for n in comm_graph.get(aid, ())
            if n != aid and str(n) in local_norm
        )
        graph[aid] = nbs

    components = _connected_components(graph, list(beliefs.keys()))
    record.graph_components = [list(comp) for comp in components]
    globally_connected = len(components) <= 1

    rng = np.random.default_rng(int(seed))
    # Delayed inbox: list of past belief snapshots.
    history: List[Dict[str, str]] = [dict(beliefs)]
    stable_streak = 0
    rounds = 0
    converged = False
    window = max(1, int(stable_window))

    for r in range(max(1, max_rounds)):
        rounds = r + 1
        # Delayed view of neighbor beliefs.
        delay = max(0, int(delay_rounds))
        view_idx = max(0, len(history) - 1 - delay)
        neighbor_view = history[view_idx]
        nxt: Dict[str, str] = {}
        round_messages: List[dict] = []
        for aid in beliefs:
            # Build local observation with drops.
            observed = {aid: beliefs[aid]}
            nbs_obs: List[str] = []
            for nb in graph.get(aid, ()):
                if nb not in neighbor_view:
                    continue
                if float(drop_prob) > 0.0 and rng.random() < float(drop_prob):
                    continue
                observed[nb] = neighbor_view[nb]
                nbs_obs.append(nb)
                round_messages.append(
                    {
                        "sender": nb,
                        "receiver": aid,
                        "intent": neighbor_view[nb],
                        "source_round": int(view_idx),
                    }
                )
            nxt[aid] = _neighbor_majority(aid, observed, nbs_obs)
        # Contract-level team consensus requires one shared belief over the
        # whole communication coalition.  Agreement inside disconnected
        # components is useful diagnostic information, but is not global
        # consensus and must never receive a success certificate.
        global_agreement = len(set(nxt.values())) <= 1
        changed = nxt != beliefs
        if (not changed) and global_agreement and globally_connected:
            stable_streak += 1
        else:
            stable_streak = 0
        beliefs = nxt
        history.append(dict(beliefs))
        record.message_history.append(round_messages)
        record.belief_history.append(dict(beliefs))
        record.stable_streak_history.append(int(stable_streak))
        if stable_streak >= window and global_agreement and globally_connected:
            converged = True
            break
        if rounds >= timeout_at:
            break

    record.message_rounds = rounds
    record.final_consensus = dict(beliefs)
    if converged:
        record.consensus_states = {aid: "converged" for aid in beliefs}
        record.failure_reason = None
    else:
        record.consensus_states = {aid: "timeout" for aid in beliefs}
        if not globally_connected:
            record.failure_reason = f"communication_graph_disconnected_after_{rounds}_rounds"
        else:
            record.failure_reason = f"no_stable_window_after_{rounds}_rounds"
    return record


def _connected_components(
    graph: Mapping[str, Sequence[str]], nodes: Sequence[str]
) -> List[List[str]]:
    # Weak components: communication may be directed, while a disconnected
    # weak projection is already sufficient to disprove team-wide consensus.
    undirected = {str(n): set() for n in nodes}
    for u in nodes:
        for v in graph.get(u, ()):
            if v in undirected:
                undirected[str(u)].add(str(v))
                undirected[str(v)].add(str(u))
    seen = set()
    comps: List[List[str]] = []
    for n in nodes:
        if n in seen:
            continue
        stack = [n]
        comp = []
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            comp.append(u)
            for v in undirected.get(u, ()):
                if v in nodes and v not in seen:
                    stack.append(v)
        comps.append(sorted(comp))
    return comps


def consensus_from_config(
    local_intents: Mapping[str, str],
    comm_graph: Mapping[str, Sequence[str]],
    config: Optional[DecisionLayerConfig] = None,
) -> ConsensusRecord:
    cfg = config or DecisionLayerConfig()
    return run_distributed_consensus(
        local_intents,
        comm_graph,
        enabled=bool(cfg.consensus_enabled),
        max_rounds=int(cfg.consensus_max_rounds),
        timeout_rounds=int(cfg.consensus_timeout_rounds),
        stable_window=int(getattr(cfg, "consensus_stable_window", 2)),
        drop_prob=float(getattr(cfg, "consensus_drop_prob", 0.0)),
        delay_rounds=int(getattr(cfg, "consensus_delay_rounds", 0)),
        seed=int(getattr(cfg, "seed", 0)),
    )
