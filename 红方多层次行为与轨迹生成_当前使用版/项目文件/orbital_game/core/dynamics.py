"""
CW (Clohessy-Wiltshire) 相对动力学模型

坐标系约定 (LVLH):
  x: 径向 (radial), 地心指向参考星方向为正
  y: 沿迹 (along-track), 速度方向为正
  z: 法向 (cross-track), 轨道面法向, 完成右手系

CW 方程 (圆参考轨道):
  ẍ =  2n·ẏ + 3n²·x + aₓ
  ÿ = -2n·ẋ          + aᵧ
  z̈ = -n²·z           + a_z

其中 n = √(μ/a³) 为参考轨道角速度
"""

import numpy as np


class CWDynamics:
    """Clohessy-Wiltshire 相对动力学"""

    def __init__(self, n: float):
        """
        Args:
            n: 参考轨道角速度 (rad/s)
        """
        self.n = n

    def deriv(self, state: np.ndarray, accel: np.ndarray) -> np.ndarray:
        """
        计算状态导数

        Args:
            state: [x, y, z, vx, vy, vz]  (m, m/s)  LVLH坐标
            accel: [ax, ay, az]            (m/s²)    LVLH控制加速度

        Returns:
            [vx, vy, vz, dvx, dvy, dvz]
        """
        x, y, z, vx, vy, vz = state
        ax, ay, az = accel
        n = self.n

        return np.array([
            vx,
            vy,
            vz,
            2.0 * n * vy + 3.0 * n * n * x + ax,
            -2.0 * n * vx + ay,
            -n * n * z + az,
        ])

    def propagate(self, state: np.ndarray, accel: np.ndarray,
                  dt: float, dt_sub: float) -> np.ndarray:
        """
        RK4 积分, 将状态推进 dt 秒

        在整个 dt 时间内, accel 保持恒定 (零阶保持)

        Args:
            state:  初始 [x, y, z, vx, vy, vz]
            accel:  恒定控制加速度 [ax, ay, az]  (m/s²)
            dt:     总推进时间 (s)
            dt_sub: RK4 子步长 (s)

        Returns:
            推进后的 [x, y, z, vx, vy, vz]
        """
        n_sub = max(1, int(round(dt / dt_sub)))
        h = dt / n_sub
        s = state.copy().astype(np.float64)

        for _ in range(n_sub):
            k1 = self.deriv(s, accel)
            k2 = self.deriv(s + 0.5 * h * k1, accel)
            k3 = self.deriv(s + 0.5 * h * k2, accel)
            k4 = self.deriv(s + h * k3, accel)
            s += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        return s

    def discrete_matrices(self, dt: float, dt_sub: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """
        CW 离散化矩阵 (A, B)：零输入 RK4 得 A，单位加速度 ZOH 得 B。
        与 ``propagate`` 一致，供博弈线性化使用。
        """
        dt = float(dt)
        sub = float(dt_sub if dt_sub is not None else min(dt / 10.0, 0.1))
        a = np.zeros((6, 6), dtype=np.float64)
        for i in range(6):
            e = np.zeros(6, dtype=np.float64)
            e[i] = 1.0
            a[:, i] = self.propagate(e, np.zeros(3, dtype=np.float64), dt, sub)
        b = np.zeros((6, 3), dtype=np.float64)
        for j in range(3):
            u = np.zeros(3, dtype=np.float64)
            u[j] = 1.0
            b[:, j] = self.propagate(np.zeros(6, dtype=np.float64), u, dt, sub)
        return a, b
