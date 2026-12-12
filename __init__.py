"""
无人机任务分配（UAV Task Allocation）包的入口模块。

========================================================================
包功能概述
========================================================================
本包实现了一个动态任务分配系统，用于无人机防御场景。系统中存在以下角色：

  - 我方无人机（Friendly Drones）：执行防御任务的自主无人机
  - 敌方目标群（Enemy Groups）：以不同意图（打击/侦察/诱饵/封锁）侵入防御区域的群体
  - 任务（Tasks）：根据敌方意图生成的响应任务（打击/跟踪/捕获）
  - 分配引擎（Allocation Engine）：负责将无人机指派给任务的核心调度器

========================================================================
导出策略
========================================================================
本模块通过顶层 __init__.py 暴露所有公共 API，使用者只需 "from package import X"
即可获取核心类。可视化模块和仿真模块采用"懒加载"（lazy import）策略：
只有当用户显式调用对应函数时，才会导入 Pillow 等重型依赖，避免不必要的启动开销。

========================================================================
典型用法
========================================================================
    from uav_task_allocation import (
        AllocationConfig, AllocationPlan, DynamicAllocationEngine, Task,
    )

    config = AllocationConfig()
    engine = DynamicAllocationEngine(config)
    plan = engine.allocate(tasks, drones, timestamp=0.0)

"""

# ---------------------------------------------------------------------------
# 从各子模块导入核心类和函数，方便顶层引用
# ---------------------------------------------------------------------------

from .config import AllocationConfig, PsoConfig, default_formation_requirements
from .engine import DynamicAllocationEngine
from .models import (
    AllocationPlan,
    Assignment,
    CommandType,
    DroneCommand,
    DroneState,
    EnemyGroup,
    ExecutionFeedback,
    FeedbackOutcome,
    FormationRequirement,
    Intent,
    ResponseMode,
    Task,
    TaskStatus,
)


def render_allocation_scene(*args, **kwargs):
    """
    按需加载可视化模块并渲染分配场景。

    可视化依赖 Pillow 库，这是一项可选依赖。通过懒加载（lazy import），
    只有用户主动调用此函数时才触发导入，避免在没有可视化需求的场景下
    增加启动时间和依赖负担。

    所有位置参数和关键字参数将原样传递给底层
    visualization.render_allocation_scene 函数。
    """
    # 延迟导入：只有真正需要渲染时才加载 visualization 模块
    from .visualization import render_allocation_scene as render

    return render(*args, **kwargs)


def run_closed_loop_simulation(*args, **kwargs):
    """
    按需加载并运行闭环仿真。

    闭环仿真（Closed-Loop Simulation）模拟完整的"观测→决策→执行→反馈"
    循环，用于评估任务分配算法在动态环境中的性能。同样采用懒加载策略，
    避免在仅使用分配引擎的场景下引入仿真依赖。
    """
    # 延迟导入：只有真正需要运行仿真时才加载 simulation 模块
    from .simulation import ClosedLoopSimulation

    return ClosedLoopSimulation(*args, **kwargs).run()


# ---------------------------------------------------------------------------
# __all__ 定义了 "from package import *" 时的公开接口列表
# 同时，这也作为 IDE 自动补全和文档生成的参考清单
# ---------------------------------------------------------------------------
__all__ = [
    "AllocationConfig",
    "AllocationPlan",
    "Assignment",
    "CommandType",
    "DroneState",
    "DroneCommand",
    "DynamicAllocationEngine",
    "EnemyGroup",
    "ExecutionFeedback",
    "FeedbackOutcome",
    "FormationRequirement",
    "Intent",
    "PsoConfig",
    "ResponseMode",
    "Task",
    "TaskStatus",
    "default_formation_requirements",
    "render_allocation_scene",
    "run_closed_loop_simulation",
]
