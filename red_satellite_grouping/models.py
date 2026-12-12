"""红方分组子包的数据模型。

坐标系约定（待与宋思远确认）：
  以参考圆轨道上的虚拟参考点为原点的 LVLH 相对运动坐标系：
    x 轴：径向（背离地心为正）
    y 轴：沿迹方向（沿参考轨道运动方向为正）
    z 轴：轨道面法向（与 x、y 成右手系）
  位置单位：米；速度单位：米/秒；燃料以"可用速度增量 Δv 预算（米/秒）"表示。

所有状态均为示例假设值，联调时替换。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Vector3 = tuple[float, float, float]
"""三维向量别名：(x, y, z)。"""

TARGET_KINDS: tuple[str, ...] = ("head_on", "hold", "escape")
"""高价值目标的运动类型：对向 / 保持标称轨道 / 主动逃逸。"""


@dataclass(frozen=True)
class RedSatellite:
    """红方攻击星的初始状态。"""

    sat_id: str
    position: Vector3
    velocity: Vector3
    fuel_dv: float  # 可用速度增量预算 (m/s)

    def state(self) -> np.ndarray:
        """返回 6 维状态向量 [x, y, z, vx, vy, vz]。"""
        return np.array([*self.position, *self.velocity], dtype=float)


@dataclass(frozen=True)
class BlueTarget:
    """蓝方高价值目标。

    kind 决定目标外推方式（见 dynamics.py）：
      head_on：按 CW 自由相对运动外推（对向交会）；
      hold：保持标称轨道，视作相对静止；
      escape：以常值机动速度匀速外推（主动逃逸）。
    fuel_dv 目前不参与红方分组，仅作为数据接口保留。
    """

    target_id: str
    position: Vector3
    velocity: Vector3
    fuel_dv: float
    kind: str = "hold"

    def __post_init__(self) -> None:
        if self.kind not in TARGET_KINDS:
            raise ValueError(f"未知目标类型 {self.kind!r}，应为 {TARGET_KINDS}")


@dataclass(frozen=True)
class SceneSpec:
    """子场景定义：容量与对应的高价值目标。"""

    scene_id: str
    name: str
    capacity: int
    target_id: str


@dataclass(frozen=True)
class BlueDefender:
    """蓝方普通防御星。

    红方分组算法不使用它，只用于画总览图（示意位置）。
    """

    defender_id: str
    scene_id: str
    position: Vector3


@dataclass(frozen=True)
class Scenario:
    """一次分组任务的全部输入数据。"""

    reds: tuple[RedSatellite, ...]
    targets: tuple[BlueTarget, ...]
    scenes: tuple[SceneSpec, ...]
    defenders: tuple[BlueDefender, ...] = ()
