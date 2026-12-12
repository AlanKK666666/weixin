"""
决策层：微分对策意图（研究内容一 §2）。

- 拦截 intercept：混合整数规划分配包抄扇区 + 李雅普诺夫制导律
- 追逃 pursuit：HJI（Hamilton-Jacobi-Isaacs）离散值迭代，近似最小时间捕获
- 围捕 encircle：合同目标函数 J 与环形约束
"""
from __future__ import annotations

from itertools import product
from typing import Dict, List, Optional, Tuple

import numpy as np

from .blue_intent import BlueIntent, _assigned_red_pos, _unit


def _p(env):
    return env.params


# ---------------------------------------------------------------------------
# HJI 追逃（二维约化：相对距离 r、视线闭合速度 v_r）
# ---------------------------------------------------------------------------

_HJI_CACHE: Dict[Tuple, np.ndarray] = {}


def _hji_grid_key(env) -> Tuple:
    p = env.params
    return (
        round(float(p.intent_intercept_dist_m), 1),
        round(float(getattr(p, "hji_u_max_mps2", 0.5)), 3),
        round(float(getattr(p, "hji_evader_u_max_mps2", 0.45)), 3),
        int(getattr(p, "hji_grid_n", 28)),
        int(getattr(p, "hji_iters", 40)),
    )


def solve_hji_pursuit_table(env) -> Tuple[np.ndarray, float, float, float]:
    """值迭代求解 min_u max_d 的离散 HJI（Isaacs 追逃），返回 (V, dr, dvr, vr_max)。"""
    key = _hji_grid_key(env)
    if key in _HJI_CACHE:
        return _HJI_CACHE[key]  # type: ignore[return-value]

    p = env.params
    n = int(getattr(p, "hji_grid_n", 28))
    iters = int(getattr(p, "hji_iters", 40))
    u_max = float(getattr(p, "hji_u_max_mps2", 0.5))
    d_max = float(getattr(p, "hji_evader_u_max_mps2", 0.45))
    r_max = float(getattr(p, "intent_encircle_dist_m", 55_000.0)) * 1.2
    vr_max = float(getattr(p, "intent_speed_ref_mps", 8.0)) * 2.0
    dr = r_max / n
    dvr = 2.0 * vr_max / n
    dt_h = float(getattr(p, "hji_dt", 30.0))

    V = np.full((n + 1, n + 1), 1e6, dtype=np.float64)
    V[0, :] = 0.0

    u_grid = np.linspace(-u_max, u_max, 7)
    d_grid = np.linspace(-d_max, d_max, 7)
    for _ in range(iters):
        Vn = V.copy()
        for i in range(1, n + 1):
            for j in range(n + 1):
                r = i * dr
                vr = -vr_max + j * dvr
                best_pursuer = 1e9
                for u in u_grid:
                    worst_evader = -1e9
                    for d in d_grid:
                        r_n = max(0.0, r + vr * dt_h)
                        vr_n = vr + (u - d) * dt_h
                        i_n = int(np.clip(round(r_n / dr), 0, n))
                        j_n = int(np.clip(round((vr_n + vr_max) / dvr), 0, n))
                        val = 1.0 + V[i_n, j_n]
                        worst_evader = max(worst_evader, val)
                    best_pursuer = min(best_pursuer, worst_evader)
                Vn[i, j] = best_pursuer
        V = Vn

    pack = (V, dr, dvr, vr_max)
    _HJI_CACHE[key] = pack
    return pack


def hji_pursuit_cost(env, bid: str, pred_state: np.ndarray) -> float:
    """HJI 值函数 V(r,v_r)：越大表示捕获代价越高（用于最小化）。"""
    center = _assigned_red_pos(env, bid)
    if center is None:
        return 0.0
    pos = pred_state[:3]
    vel = pred_state[3:6]
    rel = center - pos
    r = float(np.linalg.norm(rel))
    if r <= 1e-6:
        return 0.0
    u_los = rel / r
    vr = float(np.dot(vel, u_los))
    V, dr, dvr, vr_max = solve_hji_pursuit_table(env)
    i = int(np.clip(round(r / dr), 0, V.shape[0] - 1))
    j = int(np.clip(round((vr + vr_max) / dvr), 0, V.shape[1] - 1))
    scale = float(getattr(env.params, "hji_cost_scale", 0.001))
    return scale * float(V[i, j])


# ---------------------------------------------------------------------------
# 拦截：MIP 扇区分配 + 李雅普诺夫制导
# ---------------------------------------------------------------------------

_SECTORS = 6


def _sector_index(rel: np.ndarray) -> int:
    ang = float(np.arctan2(rel[1], rel[0]))
    return int(np.floor((ang + np.pi) / (2.0 * np.pi) * _SECTORS)) % _SECTORS


def mip_intercept_assignment(env, coalition_ids: List[str], target_pos: np.ndarray) -> Dict[str, int]:
    """
    混合整数规划：每星占一个包抄扇区，同扇区至多一颗星。
    ≤6 星：枚举精确解；更大编队：贪心近似（避免 6^N 组合爆炸）。
    """
    alive = [b for b in coalition_ids if b in env.crafts and env.crafts[b].alive]
    if not alive:
        return {}
    if len(alive) > 6:
        return _mip_intercept_greedy(env, alive, target_pos)
    K = min(_SECTORS, max(1, len(alive)))
    best_assign: Dict[str, int] = {}
    best_cost = float("inf")
    for sectors in product(range(K), repeat=len(alive)):
        if len(set(sectors)) != len(sectors):
            continue
        cost = 0.0
        assign = {}
        for bid, s in zip(alive, sectors):
            assign[bid] = s
            rel = target_pos - env.crafts[bid].pos
            rel_s = rel - _sector_direction(s) * float(np.dot(rel, _sector_direction(s)))
            cost += float(np.linalg.norm(rel_s))
        if cost < best_cost:
            best_cost = cost
            best_assign = assign
    return best_assign


def _mip_intercept_greedy(env, alive: List[str], target_pos: np.ndarray) -> Dict[str, int]:
    """大规模编队：按扇区侧向误差贪心分配唯一扇区。"""
    used: set = set()
    assign: Dict[str, int] = {}
    order = sorted(
        alive,
        key=lambda b: float(np.linalg.norm(env.crafts[b].pos - target_pos)),
        reverse=True,
    )
    for bid in order:
        rel = target_pos - env.crafts[bid].pos
        prefs = sorted(
            range(_SECTORS),
            key=lambda s: float(
                np.linalg.norm(
                    rel - _sector_direction(s) * float(np.dot(rel, _sector_direction(s)))
                )
            ),
        )
        for s in prefs:
            if s not in used:
                used.add(s)
                assign[bid] = s
                break
        else:
            assign[bid] = prefs[0]
    return assign


def _sector_direction(k: int) -> np.ndarray:
    ang = -np.pi + (k + 0.5) * (2.0 * np.pi / _SECTORS)
    return np.array([np.cos(ang), np.sin(ang), 0.0], dtype=np.float64)


def lyapunov_intercept_accel(
    pos: np.ndarray,
    vel: np.ndarray,
    target_pos: np.ndarray,
    target_vel: np.ndarray,
    *,
    k_p: float,
    k_d: float,
) -> np.ndarray:
    """李雅普诺夫制导：双积分器 V=e'Pe, u = -K_p e_p - K_d e_v。"""
    e_p = np.asarray(target_pos, dtype=np.float64).reshape(3) - np.asarray(pos, dtype=np.float64).reshape(3)
    e_v = np.asarray(target_vel, dtype=np.float64).reshape(3) - np.asarray(vel, dtype=np.float64).reshape(3)
    return k_p * e_p + k_d * e_v


def intercept_differential_cost(env, bid: str, pred_state: np.ndarray, teammate_preds: Optional[list]) -> float:
    p = env.params
    center = _assigned_red_pos(env, bid)
    if center is None:
        return 0.0
    pos = pred_state[:3]
    vel = pred_state[3:6]
    assign = getattr(env, "blue_intercept_sectors", {}) or {}
    sector = assign.get(bid, _sector_index(center - pos))
    u_ref = lyapunov_intercept_accel(
        pos,
        vel,
        center,
        np.zeros(3),
        k_p=float(getattr(p, "lyap_kp", 2e-5)),
        k_d=float(getattr(p, "lyap_kd", 4e-4)),
    )
    dv_need = u_ref
    cost_lyap = float(np.linalg.norm(dv_need - vel * 0.0))
    lat = center - pos
    lat = lat - _sector_direction(sector) * float(np.dot(lat, _sector_direction(sector)))
    cost_lat = float(np.linalg.norm(lat))
    w_l = float(getattr(p, "intercept_lyap_w", 1.0))
    w_m = float(getattr(p, "intercept_mip_w", 0.5))
    return w_l * cost_lyap + w_m * cost_lat * 1e-3


# ---------------------------------------------------------------------------
# 围捕：合同 J 与环形约束
# ---------------------------------------------------------------------------

def encircle_differential_cost(
    env,
    bid: str,
    pred_state: np.ndarray,
    teammate_preds: Optional[list],
) -> float:
    p = env.params
    center = _assigned_red_pos(env, bid)
    if center is None:
        return 0.0
    pos = pred_state[:3]
    vel = pred_state[3:6]
    alpha = float(getattr(p, "encircle_alpha", 0.35))
    beta = float(getattr(p, "encircle_beta_time", 0.08))
    r_enc = float(getattr(p, "encircle_formation_radius_m", 30_000.0))
    dist = float(np.linalg.norm(center - pos))
    J = alpha * (dist ** 2) + beta * max(0.0, 1.0 - float(np.linalg.norm(vel)))
    ring_violation = max(0.0, abs(dist - r_enc) - 0.05 * r_enc)
    J += alpha * (ring_violation ** 2)
    return float(J * 1e-6)


def pursuit_differential_cost(env, bid: str, pred_state: np.ndarray) -> float:
    base = hji_pursuit_cost(env, bid, pred_state)
    risk = 0.0
    try:
        from .blue_action_switch import red_maneuver_score

        motion = red_maneuver_score(env)
        risk = float(getattr(env.params, "pursuit_risk_w", 0.35)) * motion * base
    except Exception:
        pass
    return float(base + risk)


def intent_differential_cost(
    env,
    bid: str,
    pred_state: np.ndarray,
    intent: BlueIntent,
    *,
    teammate_preds: Optional[list] = None,
) -> float:
    """决策层微分对策代价（开环/纳什中应最小化）。"""
    if intent == BlueIntent.INTERCEPT:
        return intercept_differential_cost(env, bid, pred_state, teammate_preds)
    if intent == BlueIntent.ENCIRCLE:
        return encircle_differential_cost(env, bid, pred_state, teammate_preds)
    return pursuit_differential_cost(env, bid, pred_state)


def refresh_intercept_mip(env) -> Dict[str, int]:
    """为当前任务联盟刷新拦截 MIP 扇区分配。"""
    assign_all: Dict[str, int] = {}
    task = getattr(env, "blue_task_assign", {}) or {}
    by_red: Dict[str, List[str]] = {}
    for bid, rid in task.items():
        by_red.setdefault(rid, []).append(bid)
    for rid, members in by_red.items():
        if rid not in env.crafts or not env.crafts[rid].alive:
            continue
        assign_all.update(mip_intercept_assignment(env, members, env.crafts[rid].pos.copy()))
    env.blue_intercept_sectors = assign_all
    return assign_all
