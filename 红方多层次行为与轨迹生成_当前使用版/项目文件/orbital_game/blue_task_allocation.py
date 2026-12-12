"""
任务层：偏好联盟 + 一致性拍卖（研究内容一 §(1)）。

联盟特征：v(C_j) = η * V_j - Σ_i c_trans * ||p_i - p_j^red||
个体效益：u_i(C_j) = v(C_j) / max(|C_j|, n_min)，首次迭代 n_min=1。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class AuctionState:
    """局部任务分配信息 O_i 的集群级缓存。"""

    assignment: Dict[str, str] = field(default_factory=dict)
    coalition_counts: Dict[str, int] = field(default_factory=dict)
    coalition_values: Dict[str, float] = field(default_factory=dict)
    switch_counts: Dict[str, int] = field(default_factory=dict)
    random_tokens: Dict[str, float] = field(default_factory=dict)
    iterations: int = 0
    converged: bool = False


def _p(env):
    return env.params


def coalition_characteristic_value(env, rid: str, members: List[str]) -> float:
    """
    v(C_j)：蓝方目标价值（归一化）× 毁伤率 − 武器转移/打击代价（距离加权）。
    """
    if rid not in env.crafts or not env.crafts[rid].alive:
        return 0.0
    p = _p(env)
    eta = float(getattr(p, "coalition_damage_rate", 0.85))
    v_j = float(getattr(p, "coalition_red_target_value", 1.0))
    cost_km = float(getattr(p, "coalition_transfer_cost_per_km", 0.12))
    red_pos = env.crafts[rid].pos
    transfer = 0.0
    for bid in members:
        if bid not in env.crafts or not env.crafts[bid].alive:
            continue
        transfer += cost_km * float(np.linalg.norm(env.crafts[bid].pos - red_pos)) / 1000.0
    return float(eta * v_j - transfer)


def individual_utility(
    env,
    bid: str,
    rid: str,
    assignment: Dict[str, str],
    *,
    min_coalition_size: int = 1,
) -> float:
    """u_i(C_j) = v(C_j) / max(|C_j|, n_min)。"""
    members = [b for b, r in assignment.items() if r == rid]
    if bid not in members:
        members = members + [bid]
    n = max(len(members), int(min_coalition_size))
    v = coalition_characteristic_value(env, rid, members)
    return float(v / n)


def _comm_blues(env, bid: str) -> List[str]:
    radius = float(getattr(_p(env), "comm_radius_m", 120_000.0))
    if radius <= 0.0:
        return env.get_comm_neighbors(bid)
    me = env.crafts[bid].pos
    out = []
    for ob in env.blue_agents:
        if ob == bid or ob not in env.crafts or not env.crafts[ob].alive:
            continue
        if float(np.linalg.norm(env.crafts[ob].pos - me)) <= radius:
            out.append(ob)
    return out


def run_consistent_auction(env, max_iters: Optional[int] = None) -> AuctionState:
    """
    一致性拍卖：每颗蓝方选 u_i 最大且 > 0 的红方联盟；迭代至分配稳定。
    """
    p = _p(env)
    max_iters = int(max_iters if max_iters is not None else getattr(p, "auction_max_iters", 24))
    alive_blues = [b for b in env.blue_agents if b in env.crafts and env.crafts[b].alive]
    # Preference auction targets HVT only (合同 §1：对高价值目标分配).
    alive_reds = [
        r
        for r in env.red_agents
        if r in env.crafts and env.crafts[r].alive and bool(getattr(env.crafts[r], "is_hvt", False))
    ]
    if not alive_reds:
        # Fallback: any alive red if scene has no HVT flag.
        alive_reds = [r for r in env.red_agents if r in env.crafts and env.crafts[r].alive]
    state = AuctionState()
    if not alive_blues:
        return state
    if not alive_reds:
        for b in alive_blues:
            state.assignment[b] = env.red_agents[0] if env.red_agents else b
        state.converged = True
        return state

    rng = getattr(env, "rng", np.random.default_rng())
    assignment: Dict[str, str] = {}
    switch_counts: Dict[str, int] = {b: 0 for b in alive_blues}
    tokens: Dict[str, float] = {b: float(rng.random()) for b in alive_blues}

    for b in alive_blues:
        assignment[b] = alive_reds[int(rng.integers(0, len(alive_reds)))]

    for it in range(max_iters):
        n_min = 1
        changed = False
        new_assign: Dict[str, str] = {}
        # Sequential best-response in fixed order for deterministic settle.
        working = dict(assignment)
        for bid in alive_blues:
            best_rid: Optional[str] = None
            best_u = -1e18
            for rid in alive_reds:
                u = individual_utility(
                    env,
                    bid,
                    rid,
                    working,
                    min_coalition_size=n_min,
                )
                if u > best_u + 1e-12:
                    best_u = u
                    best_rid = rid
            if best_rid is None:
                best_rid = working.get(bid, alive_reds[0])
            if working.get(bid) != best_rid:
                switch_counts[bid] = switch_counts.get(bid, 0) + 1
                tokens[bid] = float(rng.random())
                changed = True
            working[bid] = best_rid
            new_assign[bid] = best_rid
        assignment = new_assign
        if not changed:
            state.converged = True
            state.iterations = it + 1
            break
    else:
        # Last iterate still a valid assignment; mark approximate convergence
        # when no agent has a strictly improving unilateral deviation.
        state.iterations = max_iters
        residual = 0.0
        for bid in alive_blues:
            cur = assignment[bid]
            cur_u = individual_utility(env, bid, cur, assignment, min_coalition_size=1)
            for rid in alive_reds:
                u = individual_utility(env, bid, rid, assignment, min_coalition_size=1)
                residual = max(residual, float(u - cur_u))
        state.converged = residual <= 1e-9

    state.assignment = assignment
    state.switch_counts = switch_counts
    state.random_tokens = tokens
    for rid in alive_reds:
        members = [b for b, r in assignment.items() if r == rid]
        state.coalition_counts[rid] = len(members)
        state.coalition_values[rid] = coalition_characteristic_value(env, rid, members)
    return state


def refresh_blue_task_layer(env) -> AuctionState:
    """供环境 reset/step 调用。"""
    if not bool(getattr(_p(env), "enable_preference_auction", True)):
        alive_blues = [b for b in env.blue_agents if b in env.crafts and env.crafts[b].alive]
        alive_reds = [r for r in env.red_agents if r in env.crafts and env.crafts[r].alive]
        assign = {}
        for i, b in enumerate(alive_blues):
            assign[b] = alive_reds[i % len(alive_reds)] if alive_reds else b
        st = AuctionState(assignment=assign, converged=True)
    else:
        st = run_consistent_auction(env)
    env.blue_task_assign = dict(st.assignment)
    env.blue_coalition_counts = dict(st.coalition_counts)
    env.blue_auction_state = st
    return st
