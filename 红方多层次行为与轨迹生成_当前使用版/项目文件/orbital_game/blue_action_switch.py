"""
行动层：开环 / 闭环动态切换（研究内容一 §3）。

- 博弈初期或红方机动平稳 → open_loop（增广拉格朗日 + 离散脉冲优化）
- 红方机动增强或对抗后期 → admm_closed_loop（有限时域 CW-LQ/ADMM）
"""
from __future__ import annotations

from typing import Dict

import numpy as np


def _p(env):
    return env.params


def red_maneuver_score(env) -> float:
    """红方相对机动强度 [0,1]。"""
    vals = []
    for rid in env.red_agents:
        c = env.crafts.get(rid)
        if c is None or not c.alive:
            continue
        cap = float(max(getattr(c, "max_total_speed_mps", 1.0), 1e-6))
        vals.append(float(np.linalg.norm(c.vel)) / cap)
    return float(np.mean(vals)) if vals else 0.0


def resolve_blue_control_backend(env) -> str:
    """
    ``GameParams.blue_control_backend``:
    - ``open_loop`` / ``admm_closed_loop``: 固定
    - ``auto``: 合同 §3 动态切换
    """
    p = _p(env)
    mode = str(getattr(p, "blue_control_backend", "auto")).lower()
    if mode in ("open_loop", "admm_closed_loop"):
        return mode
    if mode != "auto":
        return "open_loop"

    t_lim = float(max(getattr(p, "time_limit_sec", 1.0), 1.0))
    t_frac = float(getattr(env, "t_now", 0.0)) / t_lim
    red_lo = float(getattr(p, "action_switch_red_motion_lo", 0.18))
    red_hi = float(getattr(p, "action_switch_red_motion_hi", 0.42))

    motion = red_maneuver_score(env)
    previous = str(getattr(env, "blue_action_backend_resolved", "open_loop"))
    hysteresis = max(0.0, float(getattr(p, "action_switch_hysteresis", 0.03)))
    close_time = float(getattr(p, "action_switch_closed_loop_frac", 0.55))
    time_hysteresis = min(0.20, max(hysteresis, 0.02))
    time_lo = max(0.0, close_time - time_hysteresis)
    time_hi = min(1.0, close_time + time_hysteresis)
    # 双阈值滞回：已进入闭环后，只有时间和机动强度都回落到低阈值才退出；
    # 开环则需越过高阈值才进入，避免阈值附近每步抖动。
    if previous == "admm_closed_loop":
        return "open_loop" if (t_frac < time_lo and motion < red_lo) else "admm_closed_loop"
    return "admm_closed_loop" if (t_frac >= time_hi or motion >= red_hi) else "open_loop"


def snapshot_action_backend(env) -> Dict[str, str]:
    backend = resolve_blue_control_backend(env)
    env.blue_action_backend_resolved = backend
    return {"resolved": backend, "configured": str(getattr(_p(env), "blue_control_backend", "auto"))}
