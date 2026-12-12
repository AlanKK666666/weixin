"""Neighbour-consensus ADMM for a coupled feedback Nash stage equation.

Each player owns only its three stationarity rows ``M_i X = B_i`` and a
local copy of the joint stage solution.  The local primal update projects
onto that owner's affine equation set; edge consensus variables and scaled
duals enforce agreement.  A feasible common point therefore solves the
original (possibly non-potential) Nash stationarity equation.  This is an
algorithm-validation backend; nonzero row residuals are failures, not
approximate Nash certificates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class StageADMMResult:
    solution: np.ndarray
    converged: bool
    iterations: int
    primal_residual: float
    dual_residual: float
    stationarity_residual: float
    central_difference: float
    message_count: int
    history: list[dict]
    local_copies: list[np.ndarray]
    edge_consensus: list[np.ndarray]
    edge_scaled_duals: list[tuple[np.ndarray, np.ndarray]]


def solve_coupled_stage_admm(
    matrix: np.ndarray,
    rhs: np.ndarray,
    player_ids: Sequence[str],
    edges: Sequence[tuple[str, str]],
    *,
    penalty: float = 1.0,
    tolerance: float = 1.0e-7,
    max_iterations: int = 2000,
) -> StageADMMResult:
    """Solve all gain/feedforward columns together using edge-only messages."""
    ids = tuple(player_ids)
    n = len(ids)
    mat = np.asarray(matrix, dtype=float)
    target = np.asarray(rhs, dtype=float)
    if target.ndim == 1:
        target = target[:, None]
    width = 3 * n
    if mat.shape != (width, width) or target.shape[0] != width:
        raise ValueError("stage matrix/rhs dimensions do not match players")
    if n < 2 or penalty <= 0.0 or tolerance <= 0.0 or max_iterations < 1:
        raise ValueError("invalid ADMM parameters or player count")
    index = {cid: i for i, cid in enumerate(ids)}
    if len(index) != n:
        raise ValueError("duplicate player ID")
    graph_edges: list[tuple[int, int]] = []
    for left, right in edges:
        if left not in index or right not in index or left == right:
            raise ValueError("invalid communication edge")
        edge = tuple(sorted((index[left], index[right])))
        if edge not in graph_edges:
            graph_edges.append(edge)
    graph_edges.sort()
    reached = {0}
    while True:
        new = reached | {j for i, j in graph_edges if i in reached} | {
            i for i, j in graph_edges if j in reached
        }
        if new == reached:
            break
        reached = new
    if len(reached) != n:
        raise ValueError("communication graph disconnected")

    # Scale each owner's three equations together.  This is row scaling of
    # the same stationarity system, not a change to any player's objective.
    row_blocks = []
    rhs_blocks = []
    for i in range(n):
        block = mat[3 * i : 3 * i + 3]
        scale = max(float(np.linalg.norm(block, ord=2)), 1.0e-12)
        row_blocks.append(block / scale)
        rhs_blocks.append(target[3 * i : 3 * i + 3] / scale)
    degree = [sum(i in edge for edge in graph_edges) for i in range(n)]
    # Projection onto each owner's affine stationarity set avoids squaring
    # the condition number of the Nash matrix (least-squares ADMM does that).
    gram = [row_blocks[i] @ row_blocks[i].T for i in range(n)]
    cols = target.shape[1]
    local = [np.zeros((width, cols)) for _ in ids]
    consensus = [np.zeros((width, cols)) for _ in graph_edges]
    dual = [[np.zeros((width, cols)), np.zeros((width, cols))] for _ in graph_edges]
    history: list[dict] = []
    converged = False
    primal = dual_res = stationarity = float("inf")
    for iteration in range(1, max_iterations + 1):
        updated = []
        for i in range(n):
            proximal_center = np.zeros_like(local[i])
            for e, (a, b) in enumerate(graph_edges):
                if i == a or i == b:
                    side = 0 if i == a else 1
                    proximal_center += consensus[e] - dual[e][side]
            proximal_center /= degree[i]
            correction = np.linalg.solve(
                gram[i], rhs_blocks[i] - row_blocks[i] @ proximal_center
            )
            updated.append(proximal_center + row_blocks[i].T @ correction)
        local = updated
        old_consensus = [z.copy() for z in consensus]
        old_dual = [[side.copy() for side in edge] for edge in dual]
        for e, (a, b) in enumerate(graph_edges):
            consensus[e] = 0.5 * (local[a] + dual[e][0] + local[b] + dual[e][1])
            dual[e][0] += local[a] - consensus[e]
            dual[e][1] += local[b] - consensus[e]
        average = sum(local) / n
        primal = max(
            float(np.linalg.norm(local[i] - consensus[e], ord="fro"))
            for e, edge in enumerate(graph_edges) for i in edge
        )
        dual_res = penalty * max(
            float(np.linalg.norm(consensus[e] - old_consensus[e], ord="fro"))
            for e in range(len(graph_edges))
        )
        stationarity = float(np.linalg.norm(mat @ average - target, ord="fro"))
        dual_update = max(
            float(np.linalg.norm(dual[e][side] - old_dual[e][side], ord="fro"))
            for e in range(len(graph_edges)) for side in (0, 1)
        )
        max_dual_norm = max(
            float(np.linalg.norm(dual[e][side], ord="fro"))
            for e in range(len(graph_edges)) for side in (0, 1)
        )
        scale = 1.0 + float(np.linalg.norm(target, ord="fro"))
        history.append({
            "iteration": iteration,
            "primal_residual": primal,
            "dual_residual": dual_res,
            "stationarity_residual": stationarity,
            "dual_update_norm": dual_update,
            "max_scaled_dual_norm": max_dual_norm,
            "messages_exchanged": 2 * len(graph_edges),
        })
        if max(primal, dual_res, stationarity) <= tolerance * scale:
            converged = True
            break
    try:
        central = np.linalg.solve(mat, target)
        central_diff = float(np.linalg.norm(average - central, ord="fro"))
    except np.linalg.LinAlgError:
        central_diff = float("inf")
    return StageADMMResult(
        solution=average, converged=converged, iterations=iteration,
        primal_residual=primal, dual_residual=dual_res,
        stationarity_residual=stationarity, central_difference=central_diff,
        message_count=2 * len(graph_edges) * iteration,
        history=history, local_copies=local,
        edge_consensus=consensus,
        edge_scaled_duals=[(u[0], u[1]) for u in dual],
    )
