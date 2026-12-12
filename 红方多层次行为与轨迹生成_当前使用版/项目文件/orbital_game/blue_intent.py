"""
决策层：微分对策意图策略（研究内容一 §(2)）。

- 拦截 intercept：末端逼近 + 路径封锁（混合整数规划简化）
- 追逃 pursuit：攻方最小时间捕获代理（闭合速度最大化）
- 围捕 encircle：J = Σ α||p_i-p_t||² + β τ 与环形约束 ||p_i-p_t||≈r_enc
"""
from __future__ import annotations

from enum import Enum
from typing import Dict, Optional

import numpy as np


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n <= 1e-12:
        return np.zeros_like(v, dtype=np.float64)
    return v / n


class BlueIntent(str, Enum):
    INTERCEPT = "intercept"
    PURSUIT = "pursuit"
    ENCIRCLE = "encircle"


def _p(env):
    return env.params


def select_intent(env, bid: str, assigned_red: Optional[str]) -> BlueIntent:
    """连续临界状态函数：HJI 值 + 距离比 + 视线闭合速度 → 意图。"""
    if assigned_red is None or assigned_red not in env.crafts or not env.crafts[assigned_red].alive:
        return BlueIntent.PURSUIT
    p = _p(env)
    blue = env.crafts[bid]
    red = env.crafts[assigned_red]
    rel = red.pos - blue.pos
    dist = float(np.linalg.norm(rel))
    r_int = float(getattr(p, "intent_intercept_dist_m", 35_000.0))
    r_enc = float(max(getattr(p, "intent_encircle_dist_m", 55_000.0), r_int + 1.0))
    v_ref = float(max(getattr(p, "intent_speed_ref_mps", 8.0), 1e-3))

    u_los = _unit(rel)
    closure = float(np.dot(blue.vel - red.vel, u_los))
    dist_norm = float(np.clip(dist / r_enc, 0.0, 2.0))
    closure_norm = float(np.clip(closure / v_ref, -1.5, 1.5))

    hji_cost = 0.0
    if bool(getattr(p, "enable_intent_differential", True)):
        try:
            from .blue_intent_differential import hji_pursuit_cost

            pred = np.concatenate([blue.pos, blue.vel])
            hji_cost = float(hji_pursuit_cost(env, bid, pred))
        except Exception:
            hji_cost = 0.0
    hji_norm = float(np.clip(hji_cost / max(float(getattr(p, "hji_cost_scale", 0.001)), 1e-9), 0.0, 3.0))

    w_h = float(getattr(p, "intent_critical_hji_weight", 0.45))
    w_d = float(getattr(p, "intent_critical_dist_weight", 0.35))
    w_c = float(getattr(p, "intent_critical_closure_weight", 0.20))

    score_intercept = w_d * (1.0 - dist / max(r_int, 1.0)) + w_c * max(0.0, closure_norm) - w_h * hji_norm
    ring = abs(dist - 0.55 * r_enc) / max(0.45 * r_enc, 1.0)
    score_encircle = w_d * (1.0 - ring) + 0.15 * hji_norm - 0.10 * max(0.0, closure_norm - 0.5)
    score_pursuit = w_d * dist_norm + w_h * hji_norm - w_c * min(0.0, closure_norm)

    scores = {
        BlueIntent.INTERCEPT: score_intercept,
        BlueIntent.ENCIRCLE: score_encircle,
        BlueIntent.PURSUIT: score_pursuit,
    }
    return max(scores.items(), key=lambda kv: (kv[1], kv[0].value))[0]


def refresh_blue_intents(env) -> Dict[str, BlueIntent]:
    """更新每颗蓝方的当前意图。"""
    intents: Dict[str, BlueIntent] = {}
    assign = getattr(env, "blue_task_assign", {}) or {}
    for bid in env.blue_agents:
        if bid not in env.crafts or not env.crafts[bid].alive:
            continue
        rid = assign.get(bid)
        intents[bid] = select_intent(env, bid, rid)
    env.blue_intent = intents
    if bool(getattr(_p(env), "enable_intent_differential", True)):
        try:
            from .blue_intent_differential import refresh_intercept_mip

            refresh_intercept_mip(env)
        except Exception:
            pass
    if bool(getattr(_p(env), "enable_intent_consensus", True)):
        intents = run_intent_consensus(env, intents)
    return intents


def _comm_blues(env, bid: str) -> list:
    try:
        from .blue_task_allocation import _comm_blues as _cb

        return _cb(env, bid)
    except Exception:
        return env.get_comm_neighbors(bid)


def run_intent_consensus(env, local_intents: Dict[str, BlueIntent]) -> Dict[str, BlueIntent]:
    """
    通信邻域内对意图做分布式共识（多数表决，§2 简化版）。

    每星将自身与邻居的局部意图合并，取出现次数最多的意图作为集群一致意图。
    """
    out: Dict[str, BlueIntent] = {}
    for bid in env.blue_agents:
        if bid not in env.crafts or not env.crafts[bid].alive:
            continue
        votes = [local_intents.get(bid, BlueIntent.PURSUIT)]
        for nb in _comm_blues(env, bid):
            if nb in local_intents:
                votes.append(local_intents[nb])
        counts: Dict[BlueIntent, int] = {}
        for v in votes:
            counts[v] = counts.get(v, 0) + 1
        out[bid] = max(counts.items(), key=lambda kv: (kv[1], kv[0].value))[0]
    env.blue_intent = out
    env.blue_intent_local = dict(local_intents)
    return out


def _assigned_red_pos(env, bid: str) -> Optional[np.ndarray]:
    rid = (getattr(env, "blue_task_assign", {}) or {}).get(bid)
    if rid and rid in env.crafts and env.crafts[rid].alive:
        return env.crafts[rid].pos.copy()
    return env.target.copy()


def intent_action_bonus(
    env,
    bid: str,
    pred_state: np.ndarray,
    intent: BlueIntent,
    *,
    teammate_preds: Optional[list] = None,
) -> float:
    """决策层微分对策代价的负值（越小代价 → 越大 bonus）。"""
    if bool(getattr(_p(env), "enable_intent_differential", True)):
        try:
            from .blue_intent_differential import intent_differential_cost

            return -float(intent_differential_cost(env, bid, pred_state, intent, teammate_preds=teammate_preds))
        except Exception:
            pass
    return 0.0
