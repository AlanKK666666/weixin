"""
任务层：时间最优 + 最小燃料变轨窗口遍历（研究内容一 §1）。

在目标窗口内扫描变轨时长 T=k·dt，对每次 CW 零漂移传播后的状态求
单脉冲最小燃料解，取 J = ||Δv|| + w_t·T 最优的一对 (燃料, 时间)。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class TransferPlan:
    fuel_mps: float
    time_sec: float
    dv: np.ndarray
    coast_steps: int


def _lin_matrices(env, state: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    dt = float(env.params.dt)
    a = np.eye(6, dtype=np.float64)
    a[0:3, 3:6] = np.eye(3) * dt
    b = np.zeros((6, 3), dtype=np.float64)
    b[0:3, :] = np.eye(3) * dt
    b[3:6, :] = np.eye(3)
    return a, b


def min_fuel_single_pulse(env, state: np.ndarray, target_pos: np.ndarray, max_dv: float) -> Tuple[float, np.ndarray]:
    """给定状态下单脉冲到达目标位置的最小 ||Δv||（CW 脉冲线性模型）。"""
    a, b = _lin_matrices(env, state)
    x = np.asarray(state, dtype=np.float64).reshape(6)
    target_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
    pos_free = (a @ x)[:3]
    b_r = b[0:3, :]
    residual = target_pos - pos_free
    dv, *_ = np.linalg.lstsq(b_r, residual, rcond=None)
    dv = np.asarray(dv, dtype=np.float64).reshape(3)
    mag = float(np.linalg.norm(dv))
    if mag > max_dv:
        dv = dv * (max_dv / mag)
        mag = max_dv
    return mag, dv


def scan_time_fuel_window(
    env,
    bid: str,
    target_pos: np.ndarray,
    *,
    max_steps: int | None = None,
) -> TransferPlan:
    """
    在 [dt, max_steps·dt] 内遍历零漂移滑行步数，求最小燃料-时间折中解。
    """
    p = env.params
    craft = env.crafts[bid]
    max_steps = int(max_steps if max_steps is not None else getattr(p, "fuel_time_window_steps", 16))
    w_time = float(getattr(p, "fuel_time_weight", 0.02))
    dt = float(p.dt)
    max_dv = float(min(p.max_impulse_mps, craft.dv_budget_mps))

    best_merit = float("inf")
    best = TransferPlan(fuel_mps=0.0, time_sec=dt, dv=np.zeros(3), coast_steps=0)
    x0 = craft.state.copy()

    for k in range(1, max_steps + 1):
        x = x0.copy()
        for _ in range(k - 1):
            x = env.propagator.step_zero_input(x, dt=dt)
        fuel, dv = min_fuel_single_pulse(env, x, target_pos, max_dv)
        T = k * dt
        merit = fuel + w_time * T
        if merit < best_merit:
            best_merit = merit
            best = TransferPlan(fuel_mps=fuel, time_sec=T, dv=dv, coast_steps=k - 1)

    if not np.isfinite(best.fuel_mps):
        best = TransferPlan(fuel_mps=0.0, time_sec=dt, dv=np.zeros(3), coast_steps=0)
    return best


def coalition_fuel_time_cost(env, members: List[str], target_pos: np.ndarray) -> Tuple[float, Dict[str, TransferPlan]]:
    """联盟内各星对同一目标点的燃料-时间代价之和。"""
    plans: Dict[str, TransferPlan] = {}
    total_fuel = 0.0
    w_time = float(getattr(env.params, "fuel_time_weight", 0.02))
    for bid in members:
        if bid not in env.crafts or not env.crafts[bid].alive:
            continue
        plan = scan_time_fuel_window(env, bid, target_pos)
        plans[bid] = plan
        total_fuel += plan.fuel_mps + w_time * plan.time_sec
    return float(total_fuel), plans


def assignment_transfer_penalty(env, bid: str, rid: str) -> float:
    """用于拍卖的标量惩罚：燃料-时间窗口最优解。"""
    if rid not in env.crafts or not env.crafts[rid].alive:
        return 0.0
    target = env.crafts[rid].pos
    plan = scan_time_fuel_window(env, bid, target)
    scale = float(getattr(env.params, "fuel_time_cost_scale", 0.08))
    return scale * (plan.fuel_mps + float(getattr(env.params, "fuel_time_weight", 0.02)) * plan.time_sec)
