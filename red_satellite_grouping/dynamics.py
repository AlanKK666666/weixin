"""相对运动动力学模块：抽象接口 + Hill-CW 线性实现。

========================================================================
为什么先用 CW
========================================================================
课题最终需要"非线性轨道模型约束"。本阶段用 Hill-Clohessy-Wiltshire
线性相对运动，原因是它有解析状态转移矩阵，两脉冲转移可以直接解线性
方程，便于先把分组算法流程跑通。

算法其余部分只依赖 DynamicsModel 接口。后续要换成"二体 + J2 + 大气
阻力"等多源非线性模型，只需实现同一接口（例如用打靶法求 v0'）。

坐标系：LVLH，x 径向、y 沿迹、z 法向。
  x'' = 3n²x + 2n y' ，  y'' = -2n x' ，  z'' = -n² z
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .models import BlueTarget, RedSatellite


@dataclass
class DynamicsConfig:
    """CW 动力学与时间网格配置。"""

    mean_motion: float = 1.1e-3      # 参考轨道平均角速度 n (rad/s)，约 95 分钟周期
    t_min: float = 300.0             # 转移时间搜索下界 (s)
    t_max: float = 7000.0            # 转移时间搜索上界 (s)，约 1.2 个轨道周期
    dt: float = 20.0                 # 时间网格步长 (s)
    include_arrival_dv: bool = False  # 是否计入到达时的相对速度匹配 Δv2（交会）；False 为拦截
    singular_tol: float = 1e-3       # Φ_rv 近奇异判定的无量纲阈值
    # 持续加速度上限 (m/s²)：为 None 时不限制。给定后，要求转移所需的 Δv 能在 t 秒内
    # 以不超过该加速度烧完（Δv ≤ a_max·t）。预算很大时，"最早可行时刻"会退化为网格下界，
    # 此约束把到达时间与距离、机动能力联系起来（宋同学场景的单步脉冲上限折算约 0.01 m/s²）。
    max_accel: float | None = None


class DynamicsModel(ABC):
    """动力学抽象接口：分组算法只通过它获取时间/燃料代价。"""

    @abstractmethod
    def propagate(self, state: np.ndarray, t: float) -> np.ndarray:
        """把 6 维相对状态 [r, v] 外推 t 秒。"""

    @abstractmethod
    def target_state(self, target: BlueTarget, t: float) -> np.ndarray:
        """目标在 t 时刻的 6 维状态（按 target.kind 外推）。"""

    @abstractmethod
    def transfer_velocity(
        self, red: RedSatellite, target: BlueTarget, t: float
    ) -> np.ndarray | None:
        """红星在 t 时刻到达目标所需的出发速度 v0'；奇异或无解返回 None。"""

    @abstractmethod
    def min_time_cost(self, red: RedSatellite, target: BlueTarget) -> tuple[float, float]:
        """返回 (T, Δv)：满足燃料预算的最短到达时间及对应速度增量；不可行为 (inf, inf)。"""

    def simulate_transfer(
        self, red: RedSatellite, target: BlueTarget, t_arrive: float, n_points: int = 120
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """仿真转移轨迹，返回 (时间序列, 红星位置序列, 目标位置序列)。与具体模型无关。"""
        v0 = self.transfer_velocity(red, target, t_arrive)
        if v0 is None:
            raise ValueError("该时刻转移奇异，无法仿真")
        s0 = np.concatenate([np.asarray(red.position, float), v0])
        ts = np.linspace(0.0, t_arrive, n_points)
        red_traj = np.array([self.propagate(s0, t)[:3] for t in ts])
        tgt_traj = np.array([self.target_state(target, t)[:3] for t in ts])
        return ts, red_traj, tgt_traj


class ClohessyWiltshireModel(DynamicsModel):
    """Hill-CW 线性相对运动模型（解析状态转移矩阵，纯 numpy）。"""

    def __init__(self, config: DynamicsConfig | None = None) -> None:
        self.cfg = config or DynamicsConfig()
        self._grid = np.arange(self.cfg.t_min, self.cfg.t_max + 1e-9, self.cfg.dt)

    # ------------------------------------------------------------------
    # 状态转移矩阵（对时间数组批量构造，避免在时间网格上写 Python 循环）
    # ------------------------------------------------------------------
    def _stm_blocks(
        self, t: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """返回 Φ_rr, Φ_rv, Φ_vr, Φ_vv，形状均为 (K, 3, 3)。"""
        n = self.cfg.mean_motion
        t = np.atleast_1d(np.asarray(t, dtype=float))
        nt = n * t
        s, c = np.sin(nt), np.cos(nt)
        k = len(t)
        rr, rv, vr, vv = (np.zeros((k, 3, 3)) for _ in range(4))
        rr[:, 0, 0] = 4 - 3 * c
        rr[:, 1, 0] = 6 * (s - nt)
        rr[:, 1, 1] = 1.0
        rr[:, 2, 2] = c
        rv[:, 0, 0] = s / n
        rv[:, 0, 1] = 2 * (1 - c) / n
        rv[:, 1, 0] = 2 * (c - 1) / n
        rv[:, 1, 1] = (4 * s - 3 * nt) / n
        rv[:, 2, 2] = s / n
        vr[:, 0, 0] = 3 * n * s
        vr[:, 1, 0] = 6 * n * (c - 1)
        vr[:, 2, 2] = -n * s
        vv[:, 0, 0] = c
        vv[:, 0, 1] = 2 * s
        vv[:, 1, 0] = -2 * s
        vv[:, 1, 1] = 4 * c - 3
        vv[:, 2, 2] = c
        return rr, rv, vr, vv

    def _solve_rv(self, rv: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        """批量解 Φ_rv v = rhs。

        Φ_rv 分成面内 2×2 与法向标量两块，用解析逆代替通用求解器。
        这样奇异时刻可以逐点置 nan，而不是让整批 numpy.linalg.solve 抛异常：
          面内奇异：nt = 2kπ（det ∝ 8 - 8cos nt - 3nt·sin nt）；
          法向奇异：nt = kπ（sin nt = 0）。
        """
        n = self.cfg.mean_motion
        a, b = rv[:, 0, 0], rv[:, 0, 1]
        d, e = rv[:, 1, 0], rv[:, 1, 1]
        g = rv[:, 2, 2]
        det = a * e - b * d
        bad = (np.abs(det) < self.cfg.singular_tol / n**2) | (np.abs(g) < self.cfg.singular_tol / n)
        with np.errstate(divide="ignore", invalid="ignore"):
            vx = (e * rhs[:, 0] - b * rhs[:, 1]) / det
            vy = (-d * rhs[:, 0] + a * rhs[:, 1]) / det
            vz = rhs[:, 2] / g
        v = np.stack([vx, vy, vz], axis=1)
        v[bad] = np.nan
        return v

    # ------------------------------------------------------------------
    # 目标外推
    # ------------------------------------------------------------------
    def _target_batch(self, target: BlueTarget, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r0 = np.asarray(target.position, dtype=float)
        v0 = np.asarray(target.velocity, dtype=float)
        k = len(t)
        if target.kind == "hold":
            return np.tile(r0, (k, 1)), np.zeros((k, 3))
        if target.kind == "escape":
            return r0 + t[:, None] * v0, np.tile(v0, (k, 1))
        rr, rv, vr, vv = self._stm_blocks(t)
        pos = np.einsum("kij,j->ki", rr, r0) + np.einsum("kij,j->ki", rv, v0)
        vel = np.einsum("kij,j->ki", vr, r0) + np.einsum("kij,j->ki", vv, v0)
        return pos, vel

    def target_state(self, target: BlueTarget, t: float) -> np.ndarray:
        pos, vel = self._target_batch(target, np.array([float(t)]))
        return np.concatenate([pos[0], vel[0]])

    def propagate(self, state: np.ndarray, t: float) -> np.ndarray:
        state = np.asarray(state, dtype=float)
        rr, rv, vr, vv = self._stm_blocks(np.array([float(t)]))
        r = rr[0] @ state[:3] + rv[0] @ state[3:]
        v = vr[0] @ state[:3] + vv[0] @ state[3:]
        return np.concatenate([r, v])

    # ------------------------------------------------------------------
    # 两脉冲转移
    # ------------------------------------------------------------------
    def _transfer_batch(
        self, red: RedSatellite, target: BlueTarget, t: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """对一组到达时间 t 求出发速度 v0' 与总 Δv。

        v0' = Φ_rv^{-1} (r_H(t) - Φ_rr r_i0)，Δv1 = |v0' - v_i0|；
        可选 Δv2 = |v_f - v_H(t)|，v_f = Φ_vr r_i0 + Φ_vv v0'。
        """
        r0 = np.asarray(red.position, dtype=float)
        v0 = np.asarray(red.velocity, dtype=float)
        rr, rv, vr, vv = self._stm_blocks(t)
        r_tgt, v_tgt = self._target_batch(target, t)
        rhs = r_tgt - np.einsum("kij,j->ki", rr, r0)
        v_dep = self._solve_rv(rv, rhs)
        dv = np.linalg.norm(v_dep - v0, axis=1)
        if self.cfg.include_arrival_dv:
            v_arr = np.einsum("kij,j->ki", vr, r0) + np.einsum("kij,kj->ki", vv, v_dep)
            dv = dv + np.linalg.norm(v_arr - v_tgt, axis=1)
        return v_dep, dv

    def transfer_velocity(
        self, red: RedSatellite, target: BlueTarget, t: float
    ) -> np.ndarray | None:
        v, _ = self._transfer_batch(red, target, np.array([float(t)]))
        return v[0] if np.all(np.isfinite(v[0])) else None

    def min_time_cost(self, red: RedSatellite, target: BlueTarget) -> tuple[float, float]:
        """在时间网格上取第一个满足 Δv ≤ 燃料预算的时刻。

        注意：取"最早可行时刻"意味着 Δv 通常贴近预算边界。
        这是需求中明确的定义，局限见文档。
        """
        _, dv = self._transfer_batch(red, target, self._grid)
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(dv) & (dv <= red.fuel_dv)
            if self.cfg.max_accel is not None:
                ok &= dv <= self.cfg.max_accel * self._grid
        if not ok.any():
            return float("inf"), float("inf")
        k = int(np.argmax(ok))
        return float(self._grid[k]), float(dv[k])
