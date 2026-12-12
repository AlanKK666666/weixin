"""示例假设数据（联调时替换）。

!!! 本文件所有红蓝状态、燃料、防御星位置均为"示例假设值，联调时替换" !!!
几何设计（LVLH，单位 m、m/s；水平为沿迹 y，竖直为径向 x）：
  A 组：H1 位于 (1500, 0)，沿 -y 缓慢运动（接近 CW 有界相对轨道 y' = -2n·x）；
        4 颗红星在 y≈-30~-52 km 处沿 +y 以 10~13 m/s 迎面逼近 -> 高闭合速度、κ≈-1。
  B 组：H2 在 (0, 100 km) 保持静止；3 颗红星距它 24~32 km，以 5~6.5 m/s 中等速度逼近。
  C 组：H3 在 (-1 km, 200 km) 以 8 m/s 沿 +y 逃逸；3 颗红星在其后 18~32 km，
        以 10.8~12.5 m/s 同向追赶 -> κ≈+1、红在目标后方、闭合速度 2.5~4.5 m/s。
各组分别加入了一些非典型的初值（R04 偏航、R07 稍靠近 C 区域），
使它们对别的场景也有一点偏好，避免"一眼看出"的分类。
沿径向 x 的偏移控制在几 km 内，因为 CW 下径向偏移会造成沿迹漂移（约 -1.5·n·x）。
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .models import BlueDefender, BlueTarget, RedSatellite, SceneSpec, Scenario

# 期望分组：仅用于对照/测试，算法内部不使用
EXPECTED_PARTITION: dict[str, list[str]] = {
    "A": ["R01", "R02", "R03", "R04"],
    "B": ["R05", "R06", "R07"],
    "C": ["R08", "R09", "R10"],
}

# (ID, 位置 m, 速度 m/s, 燃料预算 m/s) —— 示例假设值，联调时替换
_RED_STATES = [
    ("R01", (-2000.0, -45000.0, 600.0), (0.4, 12.0, 0.0), 35.0),
    ("R02", (1200.0, -52000.0, -400.0), (-0.3, 13.0, 0.1), 38.0),
    ("R03", (3000.0, -40000.0, 300.0), (0.2, 10.5, 0.0), 33.0),
    ("R04", (-2500.0, -30000.0, -200.0), (3.0, 9.5, -0.1), 36.0),
    ("R05", (-2000.0, 68000.0, 300.0), (0.2, 5.2, 0.0), 30.0),
    ("R06", (2500.0, 132000.0, -300.0), (-0.1, -4.8, 0.1), 28.0),
    ("R07", (-4000.0, 76000.0, 100.0), (0.3, 6.5, 0.0), 32.0),
    ("R08", (-3000.0, 175000.0, 400.0), (0.2, 12.5, 0.0), 36.0),
    ("R09", (1500.0, 182000.0, -300.0), (-0.1, 10.8, 0.1), 34.0),
    ("R10", (-2500.0, 168000.0, 200.0), (0.1, 11.0, 0.0), 38.0),
]


def build_sample_scenario() -> Scenario:
    """构造示例场景。"""
    reds = tuple(RedSatellite(i, p, v, f) for i, p, v, f in _RED_STATES)
    targets = (
        # H1 燃料最少、对向；H2 中等、保持；H3 最多、主动逃逸
        BlueTarget("H1", (1500.0, 0.0, 0.0), (0.0, -3.3, 0.0), 30.0, "head_on"),
        BlueTarget("H2", (0.0, 100000.0, 0.0), (0.0, 0.0, 0.0), 60.0, "hold"),
        BlueTarget("H3", (-1000.0, 200000.0, 0.0), (0.0, 8.0, 0.0), 120.0, "escape"),
    )
    scenes = (
        SceneSpec("A", "对向博弈", 4, "H1"),
        SceneSpec("B", "保持轨道", 3, "H2"),
        SceneSpec("C", "同向追逃", 3, "H3"),
    )
    defenders = (
        BlueDefender("B01", "A", (-2500.0, 5000.0, 0.0)),
        BlueDefender("B02", "A", (4000.0, 9000.0, 0.0)),
        BlueDefender("B03", "A", (500.0, 14000.0, 0.0)),
        BlueDefender("B04", "B", (-2500.0, 96000.0, 0.0)),
        BlueDefender("B05", "B", (3000.0, 104000.0, 0.0)),
        BlueDefender("B06", "C", (2500.0, 205000.0, 0.0)),
        BlueDefender("B07", "C", (-4000.0, 212000.0, 0.0)),
    )
    return Scenario(reds, targets, scenes, defenders)


def perturb_scenario(
    scenario: Scenario, seed: int, pos_sigma: float = 500.0, vel_sigma: float = 0.3
) -> Scenario:
    """给红星初值加高斯扰动，用于稳定性统计。目标与燃料预算保持不变。"""
    rng = np.random.default_rng(seed)
    new_reds = []
    for r in scenario.reds:
        pos = tuple(float(x) for x in np.asarray(r.position) + rng.normal(0, pos_sigma, 3))
        vel = tuple(float(x) for x in np.asarray(r.velocity) + rng.normal(0, vel_sigma, 3))
        new_reds.append(replace(r, position=pos, velocity=vel))
    return replace(scenario, reds=tuple(new_reds))
