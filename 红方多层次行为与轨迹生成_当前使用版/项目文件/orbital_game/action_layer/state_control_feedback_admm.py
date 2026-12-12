"""State-control consensus ADMM for one finite-horizon feedback Nash stage.

Each player keeps an independent joint control-policy affine map ``U_i`` and
joint next-state affine map ``X_i``.  Its local affine constraints contain the
exact dynamics ``X_i + B U_i = [A, 0]`` and only that player's Nash stationarity
rows ``R_i U_i - B_i.T P_i X_i = [0, c_i+B_i.T q_i]``.  Edge consensus and scaled
duals enforce equality of both primal maps.  A common feasible point solves
the *same* coupled stage game as the centralized Riccati recursion.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass
class StateControlStageResult:
    control: np.ndarray
    next_state: np.ndarray
    converged: bool
    iterations: int
    primal_residual: float
    dual_residual: float
    stationarity_residual: float
    dynamics_residual: float
    central_difference: float
    message_count: int
    history: list[dict]
    final_local_state_copies: list[np.ndarray]
    final_local_control_copies: list[np.ndarray]
    final_edge_consensus: list[np.ndarray]
    final_edge_scaled_duals: list[tuple[np.ndarray, np.ndarray]]


def solve_state_control_feedback_stage(
    A: np.ndarray,
    Bs: Mapping[str, np.ndarray],
    P: Mapping[str, np.ndarray],
    q: Mapping[str, np.ndarray],
    R: Mapping[str, np.ndarray],
    c: Mapping[str, np.ndarray],
    ids: Sequence[str],
    edges: Sequence[tuple[str, str]],
    *,
    penalty: float = 1.0,
    tolerance: float = 1.0e-7,
    max_iterations: int = 5000,
) -> StateControlStageResult:
    ids = tuple(ids)
    n = len(ids)
    nz = int(A.shape[0])
    m = 3 * n
    cols = nz + 1
    width = m + nz
    if n < 2 or A.shape != (nz, nz) or penalty <= 0 or tolerance <= 0 or max_iterations < 1:
        raise ValueError("invalid state-control stage parameters")
    index = {cid: i for i, cid in enumerate(ids)}
    if len(index) != n:
        raise ValueError("duplicate player ID")
    graph: list[tuple[int, int]] = []
    for left, right in edges:
        if left not in index or right not in index or left == right:
            raise ValueError("invalid communication edge")
        edge = tuple(sorted((index[left], index[right])))
        if edge not in graph:
            graph.append(edge)
    graph.sort()
    reached = {0}
    while True:
        new = reached | {b for a, b in graph if a in reached} | {
            a for a, b in graph if b in reached
        }
        if new == reached:
            break
        reached = new
    if len(reached) != n:
        raise ValueError("communication graph disconnected")
    degree = [sum(i in edge for edge in graph) for i in range(n)]
    B = np.hstack([np.asarray(Bs[cid], dtype=float) for cid in ids])
    if B.shape != (nz, m):
        raise ValueError("joint control dynamics dimension mismatch")
    base = np.column_stack((A, np.zeros(nz)))
    dynamics = np.hstack((B, np.eye(nz)))
    local_rows = []
    local_rhs = []
    projectors = []
    for i, cid in enumerate(ids):
        Bi = np.asarray(Bs[cid], dtype=float)
        Pi = np.asarray(P[cid], dtype=float)
        qi = np.asarray(q[cid], dtype=float)
        Ri = np.asarray(R[cid], dtype=float)
        ci = np.asarray(c[cid], dtype=float)
        if (Bi.shape != (nz, 3) or Pi.shape != (nz, nz) or qi.shape != (nz,)
                or Ri.shape != (3, 3) or ci.shape != (3,)):
            raise ValueError("player stage block dimensions mismatch")
        stationarity = np.zeros((3, width))
        stationarity[:, 3 * i : 3 * i + 3] = Ri
        stationarity[:, m:] = -Bi.T @ Pi
        stationarity_rhs = np.zeros((3, cols))
        stationarity_rhs[:, -1] = ci + Bi.T @ qi
        rows = np.vstack((dynamics, stationarity))
        rhs = np.vstack((base, stationarity_rhs))
        scales = np.maximum(np.linalg.norm(rows, axis=1), 1.0e-12)
        normalized = rows / scales[:, None]
        local_rows.append(rows)
        local_rhs.append(rhs)
        projectors.append((normalized, rhs / scales[:, None],
                           normalized @ normalized.T))
    central_rows = np.vstack((dynamics, *(local_rows[i][nz:] for i in range(n))))
    central_rhs = np.vstack((base, *(local_rhs[i][nz:] for i in range(n))))
    try:
        central = np.linalg.solve(central_rows, central_rhs)
    except np.linalg.LinAlgError as exc:
        raise ValueError("coupled state-control stage singular") from exc

    local = [np.zeros((width, cols)) for _ in ids]
    consensus = [np.zeros((width, cols)) for _ in graph]
    dual = [[np.zeros((width, cols)), np.zeros((width, cols))] for _ in graph]
    history: list[dict] = []
    converged = False
    primal = dual_res = stationarity_res = dynamics_res = float("inf")
    for iteration in range(1, max_iterations + 1):
        updated = []
        for i in range(n):
            v = np.zeros((width, cols))
            for e, (a, b) in enumerate(graph):
                if i in (a, b):
                    side = 0 if i == a else 1
                    v += consensus[e] - dual[e][side]
            v /= degree[i]
            Ei, bi, gram = projectors[i]
            correction = np.linalg.solve(gram, bi - Ei @ v)
            updated.append(v + Ei.T @ correction)
        local = updated
        previous_z = [z.copy() for z in consensus]
        previous_u = [[side.copy() for side in edge] for edge in dual]
        for e, (a, b) in enumerate(graph):
            consensus[e] = 0.5 * (local[a] + dual[e][0] + local[b] + dual[e][1])
            dual[e][0] += local[a] - consensus[e]
            dual[e][1] += local[b] - consensus[e]
        average = sum(local) / n
        primal = max(float(np.linalg.norm(local[i] - consensus[e], ord="fro"))
                     for e, edge in enumerate(graph) for i in edge)
        dual_res = penalty * max(float(np.linalg.norm(consensus[e] - previous_z[e], ord="fro"))
                                 for e in range(len(graph)))
        dynamics_res = float(np.linalg.norm(dynamics @ average - base, ord="fro"))
        stationarity_res = max(float(np.linalg.norm(
            local_rows[i][nz:] @ average - local_rhs[i][nz:], ord="fro"
        )) for i in range(n))
        dual_update = max(float(np.linalg.norm(dual[e][j] - previous_u[e][j], ord="fro"))
                          for e in range(len(graph)) for j in (0, 1))
        scale = 1.0 + float(np.linalg.norm(central_rhs, ord="fro"))
        central_diff = float(np.linalg.norm(average - central, ord="fro"))
        history.append({
            "iteration": iteration,
            "primal_residual": primal,
            "dual_residual": dual_res,
            "dynamics_residual": dynamics_res,
            "stationarity_residual": stationarity_res,
            "central_difference": central_diff,
            "dual_update_norm": dual_update,
            "messages_exchanged": 2 * len(graph),
        })
        # A stage must meet the same central-reference and dynamics checks
        # that the coupled solver applies to its certificate. Stopping on
        # scaled ADMM residuals alone can return a 'converged' stage whose
        # central difference then invalidates that certificate.
        if (max(primal, dual_res, dynamics_res, stationarity_res) <= tolerance * scale
                and central_diff <= 1.0e-5 and dynamics_res <= 1.0e-6):
            converged = True
            break
    average = sum(local) / n
    central_diff = float(np.linalg.norm(average - central, ord="fro"))
    return StateControlStageResult(
        control=average[:m], next_state=average[m:], converged=converged,
        iterations=iteration, primal_residual=primal, dual_residual=dual_res,
        stationarity_residual=stationarity_res, dynamics_residual=dynamics_res,
        central_difference=central_diff,
        message_count=2 * len(graph) * iteration,
        history=history,
        final_local_state_copies=[x[m:].copy() for x in local],
        final_local_control_copies=[x[:m].copy() for x in local],
        final_edge_consensus=[z.copy() for z in consensus],
        final_edge_scaled_duals=[(edge[0].copy(), edge[1].copy()) for edge in dual],
    )
