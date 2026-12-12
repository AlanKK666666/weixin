"""分配器模块 —— 任务分配算法的统一入口。

本模块聚合了系统中所有可用的任务分配算法实现，供 ``DynamicAllocationEngine``
（动态分配引擎）根据配置选择使用。三种分配器各具特点：

- ``GreedyAllocator``（贪心分配器）：按任务优先级逐个满足，速度快，适合实时场景；
- ``ExactAllocator``（精确分配器）：暴力枚举所有可能的分配方案，结果最优但仅适合小规模机群；
- ``ImprovedParticleSwarmAllocator``（改进粒子群分配器）：基于粒子群优化的大规模近似求解，
  兼顾求解质量与时间开销。

所有分配器均遵循统一接口：接收 ``AllocationProblem``（分配问题抽象），
返回 ``AllocationPlan``（分配方案）。
"""

from .exact import ExactAllocator
from .greedy import GreedyAllocator
from .pso import ImprovedParticleSwarmAllocator

__all__ = ["ExactAllocator", "GreedyAllocator", "ImprovedParticleSwarmAllocator"]
