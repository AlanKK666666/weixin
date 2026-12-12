"""
演示脚本 —— 构造典型对抗场景并验证任务分配引擎。

本模块定义了一个 8v8 无人机对抗的演示场景，包含三个连续阶段：
  阶段1（t=0s）：初始探测，3个敌方编队进入视野，引擎生成首次分配方案
  阶段2（t=22s）：打击任务完成，验证资源回收与再分配
  阶段3（t=45s）：侦察编队撤离，验证跟踪任务自动取消

核心函数:
  - intent_probabilities(): 构造以指定意图为主的概率分布
  - make_demo_engine(): 构造 8 架无人机的分配引擎
  - run_demo(): 运行完整演示流程
  - print_plan(): 格式化打印分配方案
"""

from __future__ import annotations

import argparse
from pprint import pprint

from .engine import DynamicAllocationEngine
from .models import (
    DroneState,
    EnemyGroup,
    ExecutionFeedback,
    FeedbackOutcome,
    Intent,
)


def intent_probabilities(primary: Intent, confidence: float = 0.85) -> dict[Intent, float]:
    """构造以 primary 为主要意图的概率分布。

    主意图占 confidence（默认 85%），其余三种意图均分剩余 15% 各 5%。
    用于模拟雷达/电子侦察的不确定性识别结果。

    参数:
        primary: 主要意图类型
        confidence: 主要意图的置信度（0~1）
    返回:
        {意图: 概率} 字典，四个值之和恒为 1.0
    """
    remainder = (1.0 - confidence) / 3.0
    return {
        intent: confidence if intent == primary else remainder
        for intent in Intent
    }


def make_demo_engine(allocator: str) -> DynamicAllocationEngine:
    """构造演示用的分配引擎。

    创建 8 架无人机，初始位置在 (-80, -120) 附近展开分布。
    无人机编号 U-1 到 U-8，有效速度均为 25 m/s。

    参数:
        allocator: 分配算法 ("greedy" / "exact" / "pso")
    """
    drones = [
        DroneState(
            drone_id=f"UAV-{index + 1}",
            position=(-80.0 + index * 25.0, -120.0 + (index % 3) * 80.0),
            effective_speed=25.0,
        )
        for index in range(8)
    ]
    return DynamicAllocationEngine(drones, allocator=allocator)


def print_plan(title: str, plan) -> None:
    """格式化打印一次分配方案的详细信息。

    输出内容包括:
      - 分配原因、目标、求解耗时
      - 每架无人机的任务、角色、指令和预计到达时间
      - 未满足的任务（如果有）
    """
    print(f"\n{title}")
    print(f"reason={plan.reason}, objective={plan.objective}, solve={plan.solve_time_seconds:.6f}s")
    pprint(
        [
            {
                "drone": item.drone_id,
                "task": item.task_id,
                "role": item.role,
                "command": item.command.value,
                "eta": round(item.eta, 2),
            }
            for item in plan.assignments
        ]
    )
    if plan.unmet_tasks:
        print("unmet:")
        pprint([item.__dict__ for item in plan.unmet_tasks])


def run_demo(allocator: str = "greedy") -> DynamicAllocationEngine:
    """运行完整演示流程，展示三个典型场景阶段。

    演示场景构建:
      - red-strike: 突防打击编队（3架，高速向保护区逼近，威胁0.95）
      - red-recon: 抵近侦察编队（2架，低速接近，威胁0.45）
      - red-block: 掩护阻滞编队（3架，偏南方向接近，威胁0.65）
    """
    # ---- 阶段0：初始化引擎 ----
    engine = make_demo_engine(allocator)

    # ---- 定义3个敌方编队的初始参数 ----
    groups = [
        EnemyGroup(
            group_id="red-strike",
            position=(700.0, 0.0),
            velocity=(-18.0, 0.0),
            size=3,
            intent_probabilities=intent_probabilities(Intent.STRIKE),
            threat_level=0.95,
        ),
        EnemyGroup(
            group_id="red-recon",
            position=(500.0, 500.0),
            velocity=(-2.0, 1.0),
            size=2,
            intent_probabilities=intent_probabilities(Intent.RECONNAISSANCE),
            threat_level=0.45,
        ),
        EnemyGroup(
            group_id="red-block",
            position=(450.0, -500.0),
            velocity=(-3.0, 2.0),
            size=3,
            intent_probabilities=intent_probabilities(Intent.BLOCKING),
            threat_level=0.65,
        ),
    ]

    # ---- 阶段1：初始探测（t=0s） ----
    # 三个编队同时进入探测范围，引擎进行首次意图识别和任务分配
    first = engine.update_groups(groups, now=0.0, reason="initial_detection")
    assert first is not None
    print_plan("Initial allocation", first)

    # ---- 阶段2：打击任务完成（t=22s） ----
    # 模拟 red-strike 被成功拦截后，回收资源并重新分配给其他目标
    strike_task = next(task for task in engine.active_tasks() if task.group_id == "red-strike")
    strike_positions = {
        drone_id: (420.0, 20.0 * index)
        for index, drone_id in enumerate(strike_task.assigned_roles)
    }
    second = engine.apply_feedback(
        ExecutionFeedback(
            task_id=strike_task.task_id,
            outcome=FeedbackOutcome.COMPLETED,
            timestamp=22.0,
            drone_positions=strike_positions,
            reason="strike_distance_and_duration_satisfied",
        )
    )
    print_plan("After strike completion and resource reuse", second)

    # ---- 阶段3：侦察目标撤离（t=45s） ----
    # red-recon 向外机动离开警戒区，跟踪任务应自动取消
    recon = next(group for group in groups if group.group_id == "red-recon")
    recon.position = (1200.0, 650.0)
    recon.velocity = (12.0, 4.0)
    third = engine.update_groups(groups, now=45.0, reason="recon_departed")
    if third is not None:
        print_plan("After tracking target leaves warning area", third)

    # 打印最终指标快照
    print("\nMetrics")
    pprint(engine.metrics_snapshot())
    return engine


def main() -> None:
    """命令行入口。

    用法:
        python -m uav_task_allocation.demo --allocator greedy
        python -m uav_task_allocation.demo --allocator pso
    """
    parser = argparse.ArgumentParser(description="Run the UAV task-allocation demo")
    parser.add_argument(
        "--allocator",
        choices=("greedy", "exact", "pso"),
        default="greedy",
    )
    args = parser.parse_args()
    run_demo(args.allocator)


if __name__ == "__main__":
    main()
