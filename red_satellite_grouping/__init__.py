"""红方卫星"星群分组分配"独立子包。

========================================================================
功能
========================================================================
把 10 颗红方攻击星，按初始状态分成 4/3/3 三组，分别对应三个并行子场景：
  - 场景A 对向博弈（高价值目标 H1，对向交会）
  - 场景B 保持轨道（高价值目标 H2，保持标称轨道、近似静止）
  - 场景C 同向追逃（高价值目标 H3，主动逃逸，红方从后方追赶）

方法定位：基于偏好联盟博弈的星群多目标协同分配。
  1. 时间最优代价模型（CW 线性相对运动 + 两脉冲转移，接口可替换为非线性模型）；
  2. 具有偏好联盟特性的个体特征函数（场景类型匹配度）；
  3. CBBA 风格的一致性拍卖得到初始划分；
  4. 偏好联盟博弈（成对交换）精化到交换稳定划分；
  5. 与穷举最优、贪心基线对比。

========================================================================
重要说明
========================================================================
红蓝双方目前没有统一初值，联调在明年进行。本子包内所有红蓝状态均为
"示例假设值，联调时替换"，数据通过 io_schema 的 JSON 接口导入，
便于与其他同学的数据格式对齐。

运行方式（在项目根目录，即 uav_task_allocation 所在目录内）：
    python -m red_satellite_grouping.demo
"""

from __future__ import annotations

from .auction import AuctionConfig, AuctionResult, run_auction
from .coalition_game import CoalitionConfig, CoalitionResult, CoalitionValue, refine_by_swaps
from .dynamics import ClohessyWiltshireModel, DynamicsConfig, DynamicsModel
from .grouping import BaselineComparison, GroupingConfig, GroupingResult, generate_grouping
from .io_schema import load_input, result_to_dict, save_input, save_result
from .models import BlueDefender, BlueTarget, RedSatellite, SceneSpec, Scenario
from .preference import PreferenceConfig
from .scenario import EXPECTED_PARTITION, build_sample_scenario, perturb_scenario

__all__ = [
    "AuctionConfig", "AuctionResult", "run_auction",
    "CoalitionConfig", "CoalitionResult", "CoalitionValue", "refine_by_swaps",
    "ClohessyWiltshireModel", "DynamicsConfig", "DynamicsModel",
    "BaselineComparison", "GroupingConfig", "GroupingResult", "generate_grouping",
    "load_input", "result_to_dict", "save_input", "save_result",
    "BlueDefender", "BlueTarget", "RedSatellite", "SceneSpec", "Scenario",
    "PreferenceConfig",
    "EXPECTED_PARTITION", "build_sample_scenario", "perturb_scenario",
]
