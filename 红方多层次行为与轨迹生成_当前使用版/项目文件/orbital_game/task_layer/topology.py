"""Communication topology builders for the faction-agnostic task layer.

Wraps concepts from ``orbital_game.blue_comm_topology`` without requiring an
env object. Radius mode never auto-expands unless ``expand_radius=True``.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from .types import AgentSpec, CommMode


def _alive_agents(agents: Sequence[AgentSpec]) -> List[AgentSpec]:
    return [a for a in agents if a.alive]


def _adj_from_edges(
    ids: Sequence[str], edges: Iterable[Tuple[str, str]]
) -> Dict[str, Tuple[str, ...]]:
    neighbors: Dict[str, List[str]] = {i: [] for i in ids}
    for u, v in edges:
        if u == v:
            continue
        if v not in neighbors[u]:
            neighbors[u].append(v)
        if u not in neighbors[v]:
            neighbors[v].append(u)
    return {k: tuple(sorted(vs)) for k, vs in neighbors.items()}


def build_comm_graph(
    agents: Sequence[AgentSpec],
    mode: CommMode = "full",
    radius_m: float = 50_000.0,
    *,
    expand_radius: bool = False,
) -> Dict[str, Tuple[str, ...]]:
    """Build an undirected adjacency dict keyed by agent id.

    Modes
    -----
    full
        Complete graph among alive agents.
    chain
        Agents sorted by id; edges only between consecutive ids.
    radius
        Distance-based edges. When ``expand_radius=False`` (default), the
        radius is never increased even if the graph is disconnected.
    disconnected_pair
        Force at least one disconnected pair by splitting into two
        components (for connectivity experiments).
    """
    alive = _alive_agents(agents)
    ids = sorted(a.agent_id for a in alive)
    if not ids:
        return {}

    if mode == "full":
        edges = [(u, v) for i, u in enumerate(ids) for v in ids[i + 1 :]]
        return _adj_from_edges(ids, edges)

    if mode == "chain":
        edges = [(ids[i], ids[i + 1]) for i in range(len(ids) - 1)]
        return _adj_from_edges(ids, edges)

    if mode == "disconnected_pair":
        # Split into two roughly equal components; no cross edges.
        mid = max(1, len(ids) // 2)
        left, right = ids[:mid], ids[mid:]
        edges: List[Tuple[str, str]] = []
        for group in (left, right):
            for i in range(len(group) - 1):
                edges.append((group[i], group[i + 1]))
        # With a single agent the graph is trivially connected; with two
        # agents and no edge we guarantee a disconnected pair.
        return _adj_from_edges(ids, edges)

    if mode == "radius":
        by_id = {a.agent_id: a for a in alive}
        r = float(radius_m)
        r_max = max(r, 1.0e6)
        scale = 1.35

        def _radius_edges(rad: float) -> List[Tuple[str, str]]:
            out: List[Tuple[str, str]] = []
            for i, u in enumerate(ids):
                pu = by_id[u].position
                for v in ids[i + 1 :]:
                    if float(np.linalg.norm(pu - by_id[v].position)) <= rad:
                        out.append((u, v))
            return out

        graph = _adj_from_edges(ids, _radius_edges(r))
        if expand_radius:
            while not is_connected(graph) and r < r_max:
                r *= scale
                graph = _adj_from_edges(ids, _radius_edges(r))
        return graph

    raise ValueError(f"unknown communication mode: {mode!r}")


def is_connected(graph: Dict[str, Tuple[str, ...]]) -> bool:
    """Return True if the undirected graph has a single connected component."""
    nodes = list(graph.keys())
    if len(nodes) <= 1:
        return True
    start = nodes[0]
    seen = {start}
    q: deque[str] = deque([start])
    while q:
        u = q.popleft()
        for v in graph.get(u, ()):
            if v not in seen and v in graph:
                seen.add(v)
                q.append(v)
    return len(seen) == len(nodes)


# Re-export blue helper name for callers that expect the legacy symbol.
def is_fully_connected(graph: Dict[str, Tuple[str, ...]] | Dict[str, List[str]]) -> bool:
    normalized = {k: tuple(v) for k, v in graph.items()}
    return is_connected(normalized)
