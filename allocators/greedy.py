"""贪心分配器模块 —— 基于优先级的实时任务分配。

本模块实现了 ``GreedyAllocator``，一种快速、确定性的分配器。其核心思想是
**按任务优先级从高到低逐个满足**，在保证高优先级任务得到资源的前提下，
尽量减少切换开销并充分利用空闲无人机。

贪心分配器的四步流程：
1. **锁定保持**：对"必须保持当前分配"的无人机（驻留锁定或不可抢占的核心成员），
   优先锁定在当前任务中；
2. **最小联盟满足**：按任务优先级从高到低，为每个任务凑齐最低需求人数；
3. **碎片释放**：被抢占的任务若人数降至最低需求以下（碎片），释放这些无人机
   而非保持无效的部分联盟；
4. **可选成员补充**：对已满足最低需求的打击任务，若有无人机能实质性地缩短
   完成时间，则将其作为可选成员加入。

该分配器计算速度极快，适合作为实时分配的默认选择，也用于 PSO 分配器的
初始种群播种（贪心解作为一个粒子）。
"""

from __future__ import annotations

from itertools import combinations
from time import perf_counter

from ..models import AllocationPlan
from .common import (
    AllocationProblem,
    build_assignments,
    objective_for,
    unmet_tasks,
)


class GreedyAllocator:
    """优先级优先的实时分配器，支持受控抢占。

    分配策略：按任务优先级严格排序，高优先级任务先挑选无人机。
    已分配到低优先级任务的无人机可以被高优先级任务"抢占"，
    但受到驻留锁定和核心成员保护机制的约束。
    """

    name = "greedy"

    def allocate(self, problem: AllocationProblem) -> AllocationPlan:
        """执行贪心分配，返回分配方案。

        Parameters:
            problem: 分配问题抽象，包含无人机、任务、编队等全部上下文。

        Returns:
            包含分配结果、未满足任务、目标函数值和求解时间的分配方案。
        """
        started = perf_counter()
        # 获取按优先级降序排列的活跃任务列表
        tasks = problem.active_tasks
        # selected: 任务 ID → 已选中的无人机 ID 列表（分配结果）
        selected: dict[str, list[str]] = {task.task_id: [] for task in tasks}
        # owner: 无人机 ID → 当前所属任务 ID（反查映射，用于快速判断无人机是否已被分配）
        owner: dict[str, str] = {}

        # ─── 第一步：锁定保持 ───
        # 对"必须保持当前分配"的无人机（驻留锁定或不可被抢占的核心成员），
        # 将其锁定在当前任务中。这些无人机不会被后续步骤移出当前任务。
        for drone in problem.drones.values():
            if not problem.must_hold_current(drone):
                continue
            task = problem.tasks.get(drone.current_task_id or "")
            if (
                task in tasks                                    # 当前任务在活跃列表中
                and problem.assignment_allowed(drone, task)      # 分配仍然合法
                and len(selected[task.task_id]) < task.requirement.max_agents  # 未超上限
            ):
                selected[task.task_id].append(drone.drone_id)
                owner[drone.drone_id] = task.task_id

        # ─── 第二步：最小联盟满足 ───
        # 按任务优先级从高到低，为每个任务凑齐最低需求人数。
        # 高优先级任务先挑选，低优先级任务只能从剩余可用无人机中选择。
        for task in tasks:
            # 计算还需多少人 = 最低需求 - 已有（含第一步锁定的）
            needed = max(0, task.requirement.min_agents - len(selected[task.task_id]))
            if needed == 0:
                continue  # 已满足最低需求，跳过
            # 获取候选无人机列表（已按代价排序）
            candidates = self._candidates(problem, task, owner, selected)
            # 从候选中选择 needed 架，考虑同步窗口约束
            chosen = self._choose_feasible(problem, task, selected[task.task_id], candidates, needed)
            if len(chosen) < needed:
                continue  # 候选不足，无法满足最低需求，跳过
            # 将选中的无人机分配到当前任务
            for drone_id in chosen:
                # 若无人机原本在其他任务中，先从原任务移除（抢占）
                previous = owner.get(drone_id)
                if previous is not None:
                    selected[previous].remove(drone_id)
                selected[task.task_id].append(drone_id)
                owner[drone_id] = task.task_id

        # ─── 第三步：碎片释放 ───
        # 被抢占的任务可能人数降至最低需求以下，形成"碎片"。
        # 保留碎片没有意义（人数不足无法执行），除非其中有必须保持的无人机。
        # 此步释放非必须保持的碎片，使这些无人机可被后续步骤或其他任务重新利用。
        for task in tasks:
            current = selected[task.task_id]
            # 只处理 0 < 人数 < 最低需求 的情况（碎片）
            if not 0 < len(current) < task.requirement.min_agents:
                continue
            # 若碎片中有必须保持的无人机，则不释放（保持部分联盟）
            if any(
                problem.must_hold_current(problem.drones[drone_id])
                for drone_id in current
            ):
                continue
            # 释放整个碎片
            for drone_id in list(current):
                owner.pop(drone_id, None)
            current.clear()

        # ─── 第四步：可选成员补充 ───
        # 对已满足最低需求的任务（特别是打击任务），尝试添加可选成员。
        # 只有当添加某无人机能"实质性"缩短任务完成时间时才添加
        # （由 optional_agent_beneficial 判断），避免无意义的凑数。
        for task in tasks:
            # 未满足最低需求的任务不参与（先保证最低需求）
            if len(selected[task.task_id]) < task.requirement.min_agents:
                continue
            # 在未超最大人数的前提下，持续尝试添加有益的可选成员
            while len(selected[task.task_id]) < task.requirement.max_agents:
                # 筛选候选：未被占用的、当前空闲或已在本任务中的、有益的无人机
                optional_candidates = [
                    drone_id
                    for drone_id in self._candidates(
                        problem,
                        task,
                        owner,
                        selected,
                    )
                    if drone_id not in owner                          # 未被任何任务占用
                    and problem.drones[drone_id].current_task_id
                    in (None, task.task_id)                           # 当前空闲或已在本任务
                    and problem.optional_agent_beneficial(            # 添加后确实有益
                        task,
                        selected[task.task_id],
                        drone_id,
                    )
                ]
                if not optional_candidates:
                    break  # 没有更多有益候选，停止
                # 选择增益最大、代价最小的候选无人机
                drone_id = max(
                    optional_candidates,
                    key=lambda item: (
                        problem.optional_completion_gain(             # 完成时间增益（越大越好）
                            task,
                            selected[task.task_id],
                            item,
                        ),
                        -problem.assignment_cost(problem.drones[item], task),  # 代价取负（越小越好→越大）
                        item,  # ID 用于确定性排序
                    ),
                )
                selected[task.task_id].append(drone_id)
                owner[drone_id] = task.task_id

        # 构建最终分配方案
        assignments = build_assignments(problem, selected)
        return AllocationPlan(
            timestamp=problem.now,
            reason=problem.reason,
            assignments=assignments,
            unmet_tasks=unmet_tasks(problem, selected),
            objective=objective_for(problem, selected),
            solve_time_seconds=perf_counter() - started,
        )

    @staticmethod
    def _candidates(
        problem: AllocationProblem,
        target_task,
        owner: dict[str, str],
        selected: dict[str, list[str]],
    ) -> list[str]:
        """为目标任务生成候选无人机列表，按分配优先级排序。

        候选筛选规则：
        1. **已被占用的无人机**：只有当目标任务优先级高于其当前任务、
           且其当前任务有盈余（人数 > 最低需求）时才可作为候选；
           驻留锁定的无人机排除。
        2. **已被分配但未在 owner 中的无人机**（引擎分配后状态变化）：
           若其当前任务优先级 ≥ 目标任务且人数已达最低需求，则排除；
           驻留锁定的排除。
        3. **通过 assignment_allowed 的所有约束**：可行性、驻留锁定、核心成员保护。

        候选排序键 ``(source_rank, cost, drone_id)``：
        - ``source_rank``：来源优先级——已在目标任务中(0) > 当前空闲(1) > 从其他任务切换(2)；
        - ``cost``：分配代价（越低越优）；
        - ``drone_id``：保证确定性。
        """
        candidates: list[tuple[int, float, str]] = []
        for drone in problem.drones.values():
            # --- 已被占用的无人机（在 owner 映射中） ---
            if drone.drone_id in owner:
                source = problem.tasks[owner[drone.drone_id]]
                # 源任务无盈余：人数 ≤ 最低需求，不能抽走
                source_has_no_surplus = (
                    len(selected[source.task_id])
                    <= source.requirement.min_agents
                )
                # 源任务优先级更高或相等且无盈余 → 不允许抢占
                if (
                    source.priority >= target_task.priority
                    and source_has_no_surplus
                ):
                    continue
                # 驻留锁定 → 不可移动
                if problem.dwell_locked(drone):
                    continue
            # --- 已分配但不在 owner 中（状态不一致的情况） ---
            elif drone.current_task_id is not None:
                source = problem.tasks.get(drone.current_task_id)
                # 源任务优先级更高或相等且已达最低需求 → 排除
                if (
                    source
                    and source.is_active
                    and source.task_id != target_task.task_id
                    and source.priority >= target_task.priority
                    and source.assigned_count <= source.requirement.min_agents
                ):
                    continue
                if problem.dwell_locked(drone):
                    continue

            # 通过所有约束检查
            if not problem.assignment_allowed(drone, target_task):
                continue
            # 计算来源优先级：已在目标任务中(0) > 空闲(1) > 切换(2)
            if drone.current_task_id == target_task.task_id:
                source_rank = 0
            elif drone.current_task_id is None:
                source_rank = 1
            else:
                source_rank = 2
            candidates.append(
                (
                    source_rank,
                    problem.assignment_cost(drone, target_task),
                    drone.drone_id,
                )
            )
        # 按 (source_rank, cost, drone_id) 升序排列，返回无人机 ID 列表
        return [drone_id for _, _, drone_id in sorted(candidates)]

    @staticmethod
    def _choose_feasible(
        problem: AllocationProblem,
        task,
        existing: list[str],
        candidates: list[str],
        needed: int,
    ) -> list[str]:
        """从候选列表中选择 needed 架无人机，考虑同步窗口约束。

        **选择策略**：
        - 枚举所有 C(候选数, needed) 种组合；
        - 对每种组合检查同步窗口约束（若有设置）：所有成员 ETA 的最大差值
          不超过 ``synchronization_window``；
        - 在满足窗口约束的组合中，选择**切换次数最少**、**代价最低**的组合。

        **同步窗口**的意义：某些任务（如协同打击）要求所有参与者几乎同时到达，
        否则协同效果大打折扣。窗口约束确保 ETA 差异在可接受范围内。

        Returns:
            选中的无人机 ID 列表，若无可行组合则返回空列表。
        """
        if needed == 0:
            return []
        window = task.requirement.synchronization_window
        best: tuple[int, float, tuple[str, ...]] | None = None
        # 枚举所有 needed 大小的候选组合
        for candidate_group in combinations(candidates, needed):
            all_ids = existing + list(candidate_group)
            # 检查同步窗口约束
            if window is not None and len(all_ids) > 1:
                etas = [
                    problem.eta(problem.drones[drone_id], task)
                    for drone_id in all_ids
                ]
                if max(etas) - min(etas) > window:
                    continue  # 到达时间差超过窗口，跳过此组合
            # 计算此组合的总分配代价
            cost = sum(
                problem.assignment_cost(problem.drones[drone_id], task)
                for drone_id in candidate_group
            )
            # 统计需要切换任务的无人机数（切换代价高，应尽量少）
            transfer_count = sum(
                problem.drones[drone_id].current_task_id
                not in (None, task.task_id)
                for drone_id in candidate_group
            )
            # 选择键：(切换次数, 代价, 组合) ——先少切换，再低代价
            choice = (transfer_count, cost, candidate_group)
            if best is None or choice < best:
                best = choice
        return [] if best is None else list(best[2])
