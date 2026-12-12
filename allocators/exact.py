"""精确分配器模块 —— 暴力枚举的基准分配算法。

本模块实现了 ``ExactAllocator``，通过穷举所有可能的"无人机→任务/空闲"分配方案，
找到使三级字典序目标函数最优的精确解。由于搜索空间随无人机数量和任务数量
指数增长（每个空闲无人机有"空闲"或"分配到某个任务"等多种选择），
该分配器**仅适合小规模机群**（通常 ≤ 10 架无人机）。

**剪枝策略**：
1. **锁定期预分配**：对"必须保持当前分配"的无人机，直接锁定，不参与搜索；
2. **最大人数截断**：任务已达到最大人数上限时，不再尝试分配更多无人机；
3. **可行性约束**：``assignment_allowed`` 不通过的方案直接跳过；
4. **可选成员有益性**：已满足最低需求的任务，仅当添加无人机有益时才尝试；
5. **优先级保护**：不允许将无人机从更高优先级的活跃任务中抽走来分配到更低优先级的任务；
6. **同步窗口可行性**：在搜索过程中即时检查同步窗口约束，提前剪除非法分支；
7. **联盟有效性验证**：搜索到叶节点时，验证所有任务联盟人数合法
   （0 或 ≥ min_agents，且 ≤ max_agents）。

该分配器主要用作基准测试——验证贪心/PSO 分配器解的质量。
"""

from __future__ import annotations

from time import perf_counter

from ..models import AllocationPlan
from .common import (
    AllocationProblem,
    build_assignments,
    objective_for,
    unmet_tasks,
)


class ExactAllocator:
    """精确二值分配器——为小规模机群提供最优解。

    搜索方式：每个空闲无人机有"空闲"或"分配到某个任务"两种选择，
    通过深度优先搜索（DFS）枚举所有可能的分配组合，取目标函数最优者。

    角色分配在搜索完成后由 ``build_assignments`` 确定性地完成，
    因为在本模块中同一任务的所有角色共享相同的可达性和代价模型。
    """

    name = "exact"

    def allocate(self, problem: AllocationProblem) -> AllocationPlan:
        """执行精确分配，返回最优分配方案。

        Parameters:
            problem: 分配问题抽象。

        Returns:
            全局最优的分配方案（或搜索受限范围内的最优）。
        """
        started = perf_counter()
        tasks = problem.active_tasks
        # selected: 任务 ID → 已分配无人机列表
        selected: dict[str, list[str]] = {task.task_id: [] for task in tasks}
        task_by_id = {task.task_id: task for task in tasks}
        free_drones = []  # 参与搜索的空闲无人机列表

        # ─── 剪枝策略 1：锁定期预分配 ───
        # 对"必须保持当前分配"的无人机，直接锁定在当前任务中，不参与搜索。
        # 这大幅减少了搜索空间。
        for drone in sorted(problem.drones.values(), key=lambda item: item.drone_id):
            if not drone.available:
                continue  # 不可用的无人机跳过
            if problem.must_hold_current(drone) and drone.current_task_id in task_by_id:
                task = task_by_id[drone.current_task_id]
                if (
                    problem.assignment_allowed(drone, task)
                    and len(selected[task.task_id]) < task.requirement.max_agents
                ):
                    selected[task.task_id].append(drone.drone_id)
                    continue  # 已锁定，不加入 free_drones
            free_drones.append(drone)  # 加入搜索空间

        # 全局最优解记录
        best_objective: tuple[float, float, float] | None = None
        best_selected: dict[str, list[str]] | None = None

        def search(index: int) -> None:
            """深度优先搜索：递归地为 free_drones[index] 选择分配方案。

            对每架空闲无人机，尝试两种选择：
            1. 让其空闲（如果允许——核心成员不能空闲）；
            2. 分配到某个任务（需通过所有约束检查和剪枝条件）。

            当所有无人机都被处理（index == len(free_drones)）时，
            验证联盟有效性并计算目标函数值，更新全局最优。
            """
            nonlocal best_objective, best_selected
            # 递归终止：所有无人机已处理
            if index == len(free_drones):
                # 剪枝策略 7：验证所有任务联盟人数合法
                if not self._valid_coalitions(problem, selected):
                    return
                # 计算目标函数并更新最优
                objective = objective_for(problem, selected)
                if best_objective is None or objective < best_objective:
                    best_objective = objective
                    best_selected = {
                        task_id: list(drone_ids)
                        for task_id, drone_ids in selected.items()
                    }
                return

            drone = free_drones[index]

            # 选择 1：让该无人机空闲（核心成员不允许空闲 → can_idle 检查）
            if problem.can_idle(drone):
                search(index + 1)

            # 选择 2：尝试分配到每个任务
            for task in tasks:
                current = selected[task.task_id]
                # 剪枝策略 2：任务已达最大人数上限
                if len(current) >= task.requirement.max_agents:
                    continue
                # 剪枝策略 3：可行性约束
                if not problem.assignment_allowed(drone, task):
                    continue
                # 剪枝策略 4：已满足最低需求时，仅当有益才尝试添加
                if (
                    len(current) >= task.requirement.min_agents
                    and not problem.optional_agent_beneficial(
                        task,
                        current,
                        drone.drone_id,
                    )
                ):
                    continue
                # 剪枝策略 5：不允许从更高优先级的活跃任务中抽走无人机
                source = problem.tasks.get(drone.current_task_id or "")
                if (
                    source is not None
                    and source.is_active
                    and source.task_id != task.task_id
                    and task.priority <= source.priority
                ):
                    continue
                # 尝试分配 → 递归 → 回溯
                current.append(drone.drone_id)
                # 剪枝策略 6：即时检查同步窗口可行性
                if self._sync_window_feasible(problem, task, current):
                    search(index + 1)
                current.pop()  # 回溯

        # 启动搜索
        search(0)
        # 若搜索未找到任何合法解（极端情况），使用初始的锁定分配
        if best_selected is None:
            best_selected = selected
            best_objective = objective_for(problem, best_selected)

        # 构建最终分配方案
        assignments = build_assignments(problem, best_selected)
        return AllocationPlan(
            timestamp=problem.now,
            reason=problem.reason,
            assignments=assignments,
            unmet_tasks=unmet_tasks(problem, best_selected),
            objective=best_objective,
            solve_time_seconds=perf_counter() - started,
        )

    @staticmethod
    def _valid_coalitions(
        problem: AllocationProblem,
        selected: dict[str, list[str]],
    ) -> bool:
        """验证所有任务联盟的人数是否合法。

        合法联盟的条件：
        - 人数为 0（无人分配，任务未满足）——合法但会在目标函数中产生风险；
        - 或人数 ≥ 最低需求且 ≤ 最大上限——有效联盟。

        不合法：0 < 人数 < 最低需求（碎片联盟，无法执行任务且浪费资源）。
        """
        for task in problem.active_tasks:
            count = len(selected[task.task_id])
            if count != 0 and count < task.requirement.min_agents:
                return False  # 碎片联盟
            if count > task.requirement.max_agents:
                return False  # 超出上限
        return True

    @staticmethod
    def _sync_window_feasible(
        problem: AllocationProblem,
        task,
        drone_ids: list[str],
    ) -> bool:
        """检查当前联盟是否满足同步窗口约束。

        若任务设置了 ``synchronization_window``，则要求所有联盟成员的 ETA
        最大差值不超过窗口值——即所有人需要在相近时间内到达。

        无窗口设置或联盟人数 < 2 时自动通过。
        """
        window = task.requirement.synchronization_window
        if window is None or len(drone_ids) < 2:
            return True
        etas = [problem.eta(problem.drones[drone_id], task) for drone_id in drone_ids]
        return max(etas) - min(etas) <= window
