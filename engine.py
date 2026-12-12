"""动态分配引擎模块 —— 任务分配系统的中枢协调器。

本模块实现了 ``DynamicAllocationEngine``，它是整个任务分配系统的核心协调器。
引擎采用**事件驱动**架构，通过三个入口接收外部事件，并在必要时触发重分配：

**三个入口**：
1. ``update_groups``：敌方编队状态更新——编队位置、速度、意图等变化时调用；
2. ``apply_feedback``：执行反馈——无人机执行任务后报告结果（完成/失败/逃脱/继续）；
3. ``tick``：周期时钟——仿真时间推进时调用，处理过期任务和周期性检查。

**重分配触发条件**（任一满足即触发）：
- 任务生命周期事件（新任务创建、任务完成/失败/过期等）；
- 警戒区驻留超时升级（敌方编队在警戒区停留过久，需要更强的响应模式）；
- 任务集合变化（任务生成器同步后检测到变化）；
- 周期性触发（距上次重分配超过配置的 ``replanning_period``）。

**replan 流程**：
1. 过期任务处理；
2. 构建分配问题对象；
3. 修剪核心成员（移除已不合法的核心成员）；
4. 调用分配器求解；
5. 生成无人机命令（分配/重分配/释放）；
6. 更新无人机状态和任务状态；
7. 刷新核心成员集合；
8. 更新任务执行状态。

**核心成员管理**：
- 修剪（``_prune_core_members``）：在分配前移除已不可行或不合法的核心成员；
- 刷新（``_refresh_core_members``）：在分配后重新选择核心成员，
  优先保留原有核心成员，其次按执行优先级选择新成员。

**警戒区升级**（``_update_warning_zone_dwell``）：
当敌方编队在警戒区（warning_radius 范围内）持续停留超过
``max_warning_zone_dwell_time`` 时，将任务响应模式从追踪升级为捕获或打击
（取决于当前空闲无人机数量是否满足捕获需求）。

**突破检测**（``_record_protection_breaches``）：
当敌方编队侵入保护区（protected_radius 范围内）时，记录突破事件，
计入指标中的 ``protection_breach_count``。
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

from .allocators import (
    ExactAllocator,
    GreedyAllocator,
    ImprovedParticleSwarmAllocator,
)
from .allocators.common import AllocationProblem
from .config import AllocationConfig
from .geometry import dot, normalize, subtract
from .models import (
    AllocationMetrics,
    AllocationPlan,
    CommandType,
    DroneCommand,
    DroneState,
    EnemyGroup,
    ExecutionFeedback,
    FeedbackOutcome,
    ResponseMode,
    Task,
    TaskStatus,
)
from .task_generation import TaskGenerator


class DynamicAllocationEngine:
    """事件驱动的任务生命周期与动态重分配协调器。

    引擎维护无人机、敌方编队和任务的实时状态，在外部事件触发时
    调用分配器重新计算最优分配方案，并生成相应的无人机命令。

    Attributes:
        drones: 所有无人机的状态字典。
        groups: 所有敌方编队的字典。
        tasks: 所有任务（含历史）的字典。
        task_generator: 任务生成器，根据编队状态自动创建/更新任务。
        allocator: 底层分配器实例。
        metrics: 分配性能指标收集器。
        plan_history: 历史分配方案列表。
        last_replan_at: 上次重分配的时间戳。
    """

    def __init__(
        self,
        drones: Iterable[DroneState],
        config: AllocationConfig | None = None,
        allocator: str = "greedy",
    ) -> None:
        """初始化动态分配引擎。

        Parameters:
            drones: 初始无人机状态列表。
            config: 全局配置参数。None 时使用默认配置。
            allocator: 分配器类型名称——``"greedy"``、``"exact"`` 或 ``"pso"``。
        """
        self.config = config or AllocationConfig()
        drone_list = list(drones)
        self.drones = {drone.drone_id: drone for drone in drone_list}
        # 检查无人机 ID 唯一性
        if len(self.drones) != len(drone_list):
            raise ValueError("Drone IDs must be unique")
        self.groups: dict[str, EnemyGroup] = {}           # 敌方编队字典
        self.tasks: dict[str, Task] = {}                   # 任务字典
        self.task_generator = TaskGenerator(self.config)    # 任务生成器
        self.allocator = self._make_allocator(allocator, self.config)  # 底层分配器
        self.metrics = AllocationMetrics()                  # 性能指标
        self.plan_history: list[AllocationPlan] = []        # 历史方案
        self.last_replan_at: float | None = None            # 上次重分配时间
        self._departed_groups: set[str] = set()             # 已离开的编队集合
        self._pending_commands: list[DroneCommand] = []     # 待发送的无人机命令队列
        self._breached_groups: set[str] = set()             # 已突破保护区的编队集合
        self._metrics_time: float | None = None             # 指标计时基准
        self._warning_zone_entry_times: dict[str, float] = {}  # 编队进入警戒区的时间
        self._dwell_escalations: dict[str, tuple[ResponseMode, str]] = {}  # 驻留升级记录
        self._dwell_escalation_history: dict[str, ResponseMode] = {}       # 驻留升级历史

    @staticmethod
    def _make_allocator(name: str, config: AllocationConfig):
        """根据名称创建分配器实例。

        Parameters:
            name: 分配器名称——``"greedy"``、``"exact"`` 或 ``"pso"``。
            config: 全局配置（PSO 需要其中的 pso 子配置）。

        Returns:
            分配器实例。

        Raises:
            ValueError: 不支持的分配器名称。
        """
        if name == "greedy":
            return GreedyAllocator()
        if name == "exact":
            return ExactAllocator()
        if name == "pso":
            return ImprovedParticleSwarmAllocator(config.pso)
        raise ValueError("allocator must be 'greedy', 'exact', or 'pso'")

    # ──────────────────────────────────────────────────────────────
    #  入口 1：敌方编队状态更新
    # ──────────────────────────────────────────────────────────────

    def update_groups(
        self,
        groups: Iterable[EnemyGroup],
        now: float,
        reason: str = "group_update",
        replan: bool = True,
    ) -> AllocationPlan | None:
        """入口 1：更新敌方编队状态，可能在必要时触发重分配。

        处理流程：
        1. 累计时间指标；
        2. 合并新旧编队状态（保留已neutralized/controlled标记）；
        3. 处理编队离开/返回——已离开的编队若返回则重新激活；
        4. 记录保护区突破事件；
        5. 更新警戒区驻留升级；
        6. 更新警戒区状态（检测编队离开 departure zone）；
        7. 同步任务生成器（自动创建/更新/关闭任务）；
        8. 标记警戒区内的新追踪任务；
        9. 释放已终止任务的分配；
        10. 若有生命周期事件/驻留升级/任务变化/周期到期，触发重分配。

        Parameters:
            groups: 最新的敌方编队列表。
            now: 当前时间戳。
            reason: 触发原因字符串。
            replan: 是否允许触发重分配（False 时只更新状态不重分配）。

        Returns:
            重分配方案（若触发了重分配），否则 None。
        """
        self._accrue_time_metrics(now)
        # 构建新编队字典，深拷贝意图概率以避免外部修改
        incoming = {
            group.group_id: replace(
                group,
                intent_probabilities=dict(group.intent_probabilities),
            )
            for group in groups
        }
        # 处理编队离开/返回：
        # 若编队在 departure_radius 内（返回区域），从已离开集合中移除
        # 若已离开的编队未出现在新数据中，标记为不活跃
        for group_id, group in incoming.items():
            inside_departure_zone = (
                group.distance_to(self.config.protected_center)
                <= self.config.departure_radius
            )
            if inside_departure_zone:
                self._departed_groups.discard(group_id)  # 编队返回，清除离开标记
            elif group_id in self._departed_groups:
                group.active = False  # 已离开的编队标记为不活跃
        # 合并旧状态：保留已neutralized（摧毁）和controlled（控制）标记
        for group_id, old_group in self.groups.items():
            if group_id in incoming:
                incoming[group_id].neutralized |= old_group.neutralized
                incoming[group_id].controlled |= old_group.controlled
        self.groups = incoming
        # 记录保护区突破事件
        self._record_protection_breaches()

        # 更新警戒区驻留升级和警戒区状态
        dwell_escalated = self._update_warning_zone_dwell(now)
        lifecycle_event = self._update_warning_zone_state(now)
        # 同步任务生成器——根据编队状态自动创建/更新/关闭任务
        changed = self.task_generator.synchronize(
            self.groups,
            self.tasks,
            now,
            mode_overrides=self._dwell_escalations,  # 传入驻留升级覆盖
        )
        # 标记警戒区内的新追踪任务
        self._mark_new_tracking_tasks_inside_warning()
        # 释放已终止任务的无人机分配
        self._release_terminal_assignments(now)

        # 判断是否需要重分配
        if replan and (
            lifecycle_event    # 编队离开 departure zone 触发生命周期事件
            or dwell_escalated # 警戒区驻留超时升级
            or changed         # 任务集发生变化
            or self._period_elapsed(now)  # 周期性触发
        ):
            # 确定触发原因字符串
            if dwell_escalated:
                trigger = f"{reason}:warning_dwell_timeout"
            else:
                trigger = reason if not changed else f"{reason}:task_lifecycle_changed"
            return self.replan(now, trigger)
        return None

    # ──────────────────────────────────────────────────────────────
    #  入口 2：执行反馈
    # ──────────────────────────────────────────────────────────────

    def apply_feedback(self, feedback: ExecutionFeedback) -> AllocationPlan:
        """入口 2：处理无人机执行反馈，根据结果更新任务状态并触发重分配。

        反馈类型处理：
        - **CONTINUE**：任务继续执行，仅更新无人机位置后重分配
          （可能因位置变化而调整分配）；
        - **ESCAPED**：捕获任务的目标逃脱——任务回到 WAITING 状态，重新分配；
        - **COMPLETED**：任务成功完成——标记完成状态，更新编队标记
          （strike→neutralized，capture→controlled），释放分配，重分配；
        - **FAILED**：任务失败——标记失败状态，释放分配，重分配。

        对已处于终态（COMPLETED/FAILED/CANCELLED）的任务收到的重复反馈，
        直接触发重分配（``duplicate_terminal_feedback``）。

        Parameters:
            feedback: 执行反馈对象，包含任务 ID、结果、无人机位置等。

        Returns:
            重分配方案。
        """
        self._accrue_time_metrics(feedback.timestamp)
        task = self.tasks.get(feedback.task_id)
        if task is None:
            raise KeyError(f"Unknown task: {feedback.task_id}")
        # 对已终止任务的重复反馈——直接重分配
        if task.status in (
            TaskStatus.COMPLETED,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
        ):
            return self.replan(feedback.timestamp, "duplicate_terminal_feedback")

        # 更新反馈中的无人机位置
        for drone_id, position in feedback.drone_positions.items():
            if drone_id in self.drones:
                self.drones[drone_id].position = position

        # 处理 CONTINUE 反馈：任务继续执行，更新位置后重分配
        if feedback.outcome == FeedbackOutcome.CONTINUE:
            return self.replan(feedback.timestamp, "execution_feedback:continue")

        # 处理 ESCAPED 反馈：捕获目标逃脱
        if feedback.outcome == FeedbackOutcome.ESCAPED:
            if task.mode != ResponseMode.CAPTURE:
                raise ValueError("ESCAPED feedback is only valid for capture tasks")
            # 释放任务分配，任务回到等待状态
            self._release_task(task, feedback.timestamp, completed=False)
            task.status = TaskStatus.WAITING
            task.terminal_reason = feedback.reason or "capture_target_escaped"
            return self.replan(feedback.timestamp, "capture_escaped")

        # 处理 COMPLETED 反馈：任务成功完成
        if feedback.outcome == FeedbackOutcome.COMPLETED:
            task.status = TaskStatus.COMPLETED
            task.completed_at = feedback.timestamp
            task.terminal_reason = feedback.reason or "external_completion"
            # 更新编队标记：打击→摧毁，捕获→控制
            group = self.groups.get(task.group_id)
            if group is not None:
                if task.mode == ResponseMode.STRIKE:
                    group.neutralized = True    # 打击成功 → 编队被摧毁
                elif task.mode == ResponseMode.CAPTURE:
                    group.controlled = True     # 捕获成功 → 编队被控制
            # 释放任务分配，增加完成计数
            self._release_task(task, feedback.timestamp, completed=True)
            self.metrics.completed_tasks += 1
            # 同步任务生成器（可能因编队状态变化而创建新任务）
            self.task_generator.synchronize(
                self.groups,
                self.tasks,
                feedback.timestamp,
                mode_overrides=self._dwell_escalations,
            )
            return self.replan(feedback.timestamp, f"{task.mode.value}_completed")

        # 处理 FAILED 反馈：任务失败
        task.status = TaskStatus.FAILED
        task.completed_at = feedback.timestamp
        task.terminal_reason = feedback.reason or "external_failure"
        # 释放任务分配，增加失败计数
        self._release_task(task, feedback.timestamp, completed=False)
        self.metrics.failed_tasks += 1
        self.task_generator.synchronize(
            self.groups,
            self.tasks,
            feedback.timestamp,
            mode_overrides=self._dwell_escalations,
        )
        return self.replan(feedback.timestamp, f"{task.mode.value}_failed")

    # ──────────────────────────────────────────────────────────────
    #  入口 3：周期时钟
    # ──────────────────────────────────────────────────────────────

    def tick(self, now: float) -> AllocationPlan | None:
        """入口 3：周期时钟推进，处理时间驱动的状态更新。

        处理内容：
        1. 累计时间指标；
        2. 记录保护区突破事件；
        3. 更新警戒区驻留升级；
        4. 更新警戒区状态（检测编队离开）；
        5. 过期任务处理（超过 deadline 的任务标记为失败）；
        6. 同步任务生成器；
        7. 标记警戒区内的新追踪任务；
        8. 释放已终止任务的分配；
        9. 若有事件/升级/变化/周期到期，触发重分配。

        Parameters:
            now: 当前时间戳。

        Returns:
            重分配方案（若触发），否则 None。
        """
        self._accrue_time_metrics(now)
        self._record_protection_breaches()
        dwell_escalated = self._update_warning_zone_dwell(now)
        lifecycle_event = self._update_warning_zone_state(now)
        # 过期任务处理：deadline 到了但未完成的任务标记为失败
        self._expire_tasks(now)
        changed = self.task_generator.synchronize(
            self.groups,
            self.tasks,
            now,
            mode_overrides=self._dwell_escalations,
        )
        self._mark_new_tracking_tasks_inside_warning()
        self._release_terminal_assignments(now)
        # 判断是否需要重分配
        if lifecycle_event or dwell_escalated or changed or self._period_elapsed(now):
            reason = "warning_dwell_timeout" if dwell_escalated else "periodic_check"
            return self.replan(now, reason)
        return None

    def update_drone_kinematics(
        self,
        states: Iterable[DroneState],
    ) -> None:
        """更新无人机运动学状态（位置、速度等），但不覆盖分配状态。

        此方法用于在仿真循环中更新无人机的物理状态，
        而不影响引擎管理的任务分配信息（current_task_id 等）。

        Parameters:
            states: 最新的无人机运动学状态列表。
        """
        for state in states:
            current = self.drones.get(state.drone_id)
            if current is None:
                raise KeyError(f"Unknown drone: {state.drone_id}")
            # 只更新物理状态，不覆盖分配相关字段
            current.position = state.position
            current.velocity = state.velocity
            current.effective_speed = state.effective_speed
            current.available = state.available

    # ──────────────────────────────────────────────────────────────
    #  核心方法：重分配流程
    # ──────────────────────────────────────────────────────────────

    def replan(self, now: float, reason: str) -> AllocationPlan:
        """执行重分配——引擎的核心协调方法。

        完整流程：
        1. **过期处理**：将超过 deadline 的任务标记为失败；
        2. **构建问题**：将当前所有状态封装为 ``AllocationProblem``；
        3. **修剪核心成员**：移除已不可行或不合法的核心成员；
        4. **记录旧分配**：保存重分配前的无人机-任务映射（用于检测变化）；
        5. **调用分配器**：求解最优分配方案；
        6. **生成命令**：对比新旧分配，生成 ASSIGN/REASSIGN/HOLD/RELEASE 命令；
        7. **更新无人机状态**：设置新的任务 ID、角色、分配起始时间；
        8. **刷新核心成员**：根据新分配结果重新选择核心成员；
        9. **更新任务状态**：满足的→EXECUTING，不满足的→WAITING；
        10. **记录方案**：更新指标，追加历史记录。

        Parameters:
            now: 当前时间戳。
            reason: 重分配触发原因。

        Returns:
            新的分配方案。
        """
        self._accrue_time_metrics(now)
        # 1. 过期任务处理
        self._expire_tasks(now)
        # 2. 构建分配问题对象
        problem = AllocationProblem(
            drones=self.drones,
            tasks=self.tasks,
            groups=self.groups,
            now=now,
            reason=reason,
            config=self.config,
        )
        # 3. 修剪核心成员（分配前）
        self._prune_core_members(problem)
        # 4. 记录重分配前的无人机-任务-角色映射
        old_assignment = {
            drone_id: (drone.current_task_id, drone.current_role)
            for drone_id, drone in self.drones.items()
        }
        # 5. 调用分配器求解
        plan = self.allocator.allocate(problem)
        new_by_drone = plan.by_drone()
        # 6. 收集待发送命令（含之前累积的释放命令）
        commands: list[DroneCommand] = list(self._pending_commands)
        self._pending_commands.clear()

        # 清空所有活跃任务的已分配角色映射（将在下方重新填充）
        for task in self.tasks.values():
            if task.is_active:
                task.assigned_roles.clear()

        # 7. 遍历所有无人机，生成命令并更新状态
        for drone_id, drone in self.drones.items():
            old_task_id, old_role = old_assignment[drone_id]
            assignment = new_by_drone.get(drone_id)
            if assignment is None:
                # 无人机未被分配到任何任务
                if old_task_id is not None:
                    # 之前有任务 → 生成释放命令
                    commands.append(
                        DroneCommand(drone_id=drone_id, command=CommandType.RELEASE)
                    )
                    self.metrics.release_count += 1
                drone.current_task_id = None
                drone.current_role = None
                drone.assignment_started_at = None
                continue

            # 生成分配/重分配/保持命令
            commands.append(
                DroneCommand(
                    drone_id=drone_id,
                    command=assignment.command,
                    task_id=assignment.task_id,
                    role=assignment.role,
                )
            )
            # 更新指标
            if assignment.command == CommandType.REASSIGN:
                self.metrics.reassignment_count += 1
            if assignment.command in (CommandType.ASSIGN, CommandType.REASSIGN):
                self.metrics.assignment_command_count += 1
            # 资源复用统计：有完成任务记录的无人机被重新分配
            if (
                assignment.command in (CommandType.ASSIGN, CommandType.REASSIGN)
                and drone.completed_task_count > 0
            ):
                self.metrics.reused_assignment_count += 1
            # 若任务或角色发生变化，更新分配起始时间
            if old_task_id != assignment.task_id or old_role != assignment.role:
                drone.assignment_started_at = now
            # 更新无人机状态
            drone.current_task_id = assignment.task_id
            drone.current_role = assignment.role
            # 更新任务的已分配角色映射
            self.tasks[assignment.task_id].assigned_roles[drone_id] = assignment.role

        # 8. 刷新核心成员（分配后）
        self._refresh_core_members(problem)

        # 9. 更新任务执行状态
        for task in self.tasks.values():
            if not task.is_active:
                continue
            if task.is_satisfied:
                # 满足最低需求 → 进入执行状态
                task.status = TaskStatus.EXECUTING
                if task.started_at is None:
                    task.started_at = now  # 首次进入执行，记录开始时间
            else:
                # 不满足 → 回到等待状态
                task.status = TaskStatus.WAITING

        # 10. 记录方案和指标
        plan.commands = commands
        self.metrics.replanning_count += 1
        self.metrics.total_solve_time_seconds += plan.solve_time_seconds
        self.last_replan_at = now
        self.plan_history.append(plan)
        return plan

    # ──────────────────────────────────────────────────────────────
    #  核心成员管理
    # ──────────────────────────────────────────────────────────────

    def _prune_core_members(self, problem: AllocationProblem) -> None:
        """修剪核心成员——在分配前移除已不合法的成员。

        清理规则：
        1. 核心成员 ID 必须仍在该任务的已分配角色映射中
           （否则说明无人机已不再执行该任务）；
        2. 核心成员对应的无人机必须仍存在于系统中；
        3. 核心成员对当前任务必须仍然可行（ETA 在截止时间内）。

        这确保了分配器不会被过时的核心成员约束所干扰。
        """
        for task in problem.active_tasks:
            # 只保留仍在已分配角色映射中的核心成员
            task.core_drone_ids.intersection_update(task.assigned_roles)
            # 只保留仍存在且可行的核心成员
            task.core_drone_ids = {
                drone_id
                for drone_id in task.core_drone_ids
                if drone_id in self.drones
                and problem.feasible(self.drones[drone_id], task)
            }

    def _refresh_core_members(self, problem: AllocationProblem) -> None:
        """刷新核心成员——在分配后重新选择。

        选择规则：
        1. 若任务未满足最低需求，清空核心成员（无核心可言）；
        2. 保留原有核心成员中仍被分配的（``retained``）；
        3. 按 ``execution_rank``（连续性→ETA→ID）排序所有已分配无人机；
        4. 先取已保留的核心成员（按排序顺序），再从非核心成员中补齐至最低需求人数。

        这确保了核心成员集合在分配后及时更新，同时优先保持连续性。
        """
        for task in problem.active_tasks:
            assigned = set(task.assigned_roles)
            # 人数不足 → 清空核心成员
            if len(assigned) < task.requirement.min_agents:
                task.core_drone_ids.clear()
                continue
            # 保留原有核心成员中仍被分配的
            retained = task.core_drone_ids & assigned
            # 按执行优先级排序所有已分配无人机
            ranked = sorted(
                assigned,
                key=lambda drone_id: problem.execution_rank(
                    self.drones[drone_id],
                    task,
                ),
            )
            # 先取已保留的核心成员
            core = [
                drone_id
                for drone_id in ranked
                if drone_id in retained
            ]
            # 再从非核心成员中补齐
            core.extend(
                drone_id
                for drone_id in ranked
                if drone_id not in retained
            )
            # 取前 min_agents 个作为核心成员
            task.core_drone_ids = set(core[: task.requirement.min_agents])

    # ──────────────────────────────────────────────────────────────
    #  查询方法
    # ──────────────────────────────────────────────────────────────

    def active_tasks(self) -> list[Task]:
        """返回所有当前活跃的任务列表。"""
        return [task for task in self.tasks.values() if task.is_active]

    def metrics_snapshot(self) -> dict[str, float | int]:
        """返回当前性能指标的快照字典。

        包含指标：
        - 任务创建数、完成数、失败数、完成率；
        - 平均响应时间（任务创建到开始执行的时间）；
        - 当前未满足任务数、空闲无人机数；
        - 警戒区驻留升级次数、保护区突破次数；
        - 重分配次数、重分配次数、资源复用率；
        - 总闲置无人机时间、总未满足任务时间；
        - 平均求解时间。
        """
        terminal = [
            task
            for task in self.tasks.values()
            if task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED)
        ]
        completed = [
            task for task in terminal if task.status == TaskStatus.COMPLETED
        ]
        # 响应时间 = 开始执行时间 - 创建时间
        response_times = [
            task.started_at - task.created_at
            for task in self.tasks.values()
            if task.started_at is not None
        ]
        return {
            "tasks_created": len(self.tasks),
            "tasks_completed": len(completed),
            "tasks_failed": len(terminal) - len(completed),
            "task_completion_rate": (
                len(completed) / len(terminal) if terminal else 0.0
            ),
            "average_response_time": (
                sum(response_times) / len(response_times)
                if response_times
                else 0.0
            ),
            "current_unmet_tasks": sum(
                task.is_active and not task.is_satisfied
                for task in self.tasks.values()
            ),
            "current_idle_drones": sum(
                drone.available and drone.current_task_id is None
                for drone in self.drones.values()
            ),
            "warning_dwell_escalations": len(self._dwell_escalation_history),
            "protection_breaches": self.metrics.protection_breach_count,
            "replanning_count": self.metrics.replanning_count,
            "reassignment_count": self.metrics.reassignment_count,
            "release_count": self.metrics.release_count,
            "assignment_command_count": self.metrics.assignment_command_count,
            "resource_reuse_rate": self.metrics.reuse_rate,
            "total_idle_drone_time": self.metrics.total_idle_drone_time,
            "total_unmet_task_time": self.metrics.total_unmet_task_time,
            "average_solve_time_seconds": (
                self.metrics.average_solve_time_seconds
            ),
        }

    # ──────────────────────────────────────────────────────────────
    #  警戒区驻留升级
    # ──────────────────────────────────────────────────────────────

    def _update_warning_zone_dwell(self, now: float) -> bool:
        """更新警戒区驻留状态，检测是否需要升级响应模式。

        **升级逻辑**：
        当敌方编队在警戒区（warning_radius 范围内）持续停留超过
        ``max_warning_zone_dwell_time`` 时，将响应模式从追踪升级：

        - 若当前空闲无人机数 ≥ 捕获任务最低需求 → 升级为 **捕获**（CAPTURE）；
        - 否则 → 升级为 **打击**（STRIKE），因为打击通常需要更少的无人机。

        已有升级记录或已有打击任务的编队不重复升级。
        已离开警戒区的编队（且未升级过）清除其进入时间记录。

        **锁定机制**：升级一旦设置就持续生效（latch），直到编队被摧毁/控制/离开。

        Returns:
            True 表示本轮发生了新的升级事件。
        """
        escalated = False
        active_group_ids = set(self.groups)
        # 清理已不存在的编队的记录
        for group_id in list(self._warning_zone_entry_times):
            if group_id not in active_group_ids:
                self._warning_zone_entry_times.pop(group_id, None)
                self._dwell_escalations.pop(group_id, None)

        for group_id, group in self.groups.items():
            # 已被摧毁/控制/不活跃的编队——清除记录
            if not group.active or group.neutralized or group.controlled:
                self._warning_zone_entry_times.pop(group_id, None)
                self._dwell_escalations.pop(group_id, None)
                continue

            # 检查编队是否在警戒区内
            inside_warning = (
                group.distance_to(self.config.protected_center)
                <= self.config.warning_radius
            )
            if not inside_warning:
                # 不在警戒区内：若未升级过，清除进入时间（下次进入重新计时）
                if group_id not in self._dwell_escalations:
                    self._warning_zone_entry_times.pop(group_id, None)
                continue

            # 记录/获取编队进入警戒区的时间（首次进入时记录）
            entered_at = self._warning_zone_entry_times.setdefault(group_id, now)
            # 已有升级记录 → 跳过（不重复升级）
            if group_id in self._dwell_escalations:
                continue
            # 查找该编队的活跃任务
            active_task = next(
                (
                    task
                    for task in self.tasks.values()
                    if task.group_id == group_id and task.is_active
                ),
                None,
            )
            # 已有打击任务 → 无需再升级
            if active_task is not None and active_task.mode == ResponseMode.STRIKE:
                continue
            # 驻留时间未超阈值 → 不升级
            if now - entered_at < self.config.max_warning_zone_dwell_time:
                continue

            # ─── 触发升级 ───
            # 根据空闲无人机数量决定升级到捕获还是打击
            idle_count = sum(
                drone.available and drone.current_task_id is None
                for drone in self.drones.values()
            )
            capture_minimum = self.config.formations[
                ResponseMode.CAPTURE
            ].min_agents
            if idle_count >= capture_minimum:
                # 空闲无人机足够 → 升级为捕获
                mode = ResponseMode.CAPTURE
                reason = (
                    "warning_dwell_timeout:capture:"
                    f"idle={idle_count}:required={capture_minimum}"
                )
            else:
                # 空闲无人机不足 → 升级为打击（通常需求人数更少）
                mode = ResponseMode.STRIKE
                reason = (
                    "warning_dwell_timeout:strike:"
                    f"idle={idle_count}:required={capture_minimum}"
                )
            # 记录升级（latch——持续生效直到编队被处理）
            self._dwell_escalations[group_id] = (mode, reason)
            self._dwell_escalation_history[group_id] = mode
            escalated = True
        return escalated

    def warning_zone_dwell_time(self, group_id: str, now: float) -> float:
        """查询编队在警戒区的持续驻留时间。

        Parameters:
            group_id: 编队 ID。
            now: 当前时间戳。

        Returns:
            驻留时间（秒）。若编队未进入警戒区则返回 0。
        """
        entered_at = self._warning_zone_entry_times.get(group_id)
        if entered_at is None:
            return 0.0
        return max(0.0, now - entered_at)

    def dwell_escalation_mode(self, group_id: str) -> ResponseMode | None:
        """查询编队的驻留升级模式。

        优先返回当前活跃的升级模式，若无则返回历史升级模式（可能已被清除）。

        Returns:
            升级后的响应模式，或 None（未升级过）。
        """
        escalation = self._dwell_escalations.get(group_id)
        if escalation is not None:
            return escalation[0]
        return self._dwell_escalation_history.get(group_id)

    def dwell_escalation_reason(self, group_id: str) -> str | None:
        """查询编队驻留升级的原因字符串。

        Returns:
            升级原因字符串，或 None（未升级过）。
        """
        escalation = self._dwell_escalations.get(group_id)
        return escalation[1] if escalation is not None else None

    # ──────────────────────────────────────────────────────────────
    #  警戒区状态更新与突破检测
    # ──────────────────────────────────────────────────────────────

    def _update_warning_zone_state(self, now: float) -> bool:
        """更新警戒区状态，检测编队是否已离开 departure zone。

        对于追踪任务，若编队曾进入警戒区（``entered_warning_zone=True``），
        之后移动到 departure_radius 之外且正在远离（外向速度 > 0），
        则认为目标已离开——任务标记为完成。

        这处理了"敌方编队逼近后撤退"的场景：追踪任务因目标离开而成功完成。

        Returns:
            True 表示发生了生命周期事件（有任务因编队离开而完成）。
        """
        lifecycle_event = False
        for task in self.tasks.values():
            # 只处理活跃的追踪任务
            if not task.is_active or task.mode != ResponseMode.TRACK:
                continue
            group = self.groups.get(task.group_id)
            if group is None:
                continue
            # 计算编队到保护中心的距离
            distance_to_center = group.distance_to(self.config.protected_center)
            # 计算编队的外向速度（远离保护中心方向的速度分量）
            outward_direction = normalize(
                subtract(group.position, self.config.protected_center)
            )
            outward_speed = dot(group.velocity, outward_direction)
            # 编队在警戒区内 → 标记曾进入
            if distance_to_center <= self.config.warning_radius:
                task.entered_warning_zone = True
            # 曾进入警戒区 + 已到 departure zone 之外 + 正在远离 → 任务完成
            elif (
                task.entered_warning_zone
                and distance_to_center >= self.config.departure_radius
                and outward_speed > 0.0
            ):
                task.status = TaskStatus.COMPLETED
                task.completed_at = now
                task.terminal_reason = "target_left_departure_zone"
                self._release_task(task, now, completed=True)
                self.metrics.completed_tasks += 1
                # 将编队标记为已离开
                self._departed_groups.add(task.group_id)
                group.active = False
                lifecycle_event = True
        return lifecycle_event

    def _mark_new_tracking_tasks_inside_warning(self) -> None:
        """标记新创建的、已在警戒区内的追踪任务。

        新创建的追踪任务若其编队已在警戒区内，直接标记 ``entered_warning_zone``。
        这确保了后续 ``_update_warning_zone_state`` 能正确检测编队离开事件
        （因为只有曾进入警戒区的任务才会因编队离开而完成）。
        """
        for task in self.tasks.values():
            if not task.is_active or task.mode != ResponseMode.TRACK:
                continue
            group = self.groups.get(task.group_id)
            if (
                group is not None
                and group.distance_to(self.config.protected_center)
                <= self.config.warning_radius
            ):
                task.entered_warning_zone = True

    def _expire_tasks(self, now: float) -> None:
        """将超过截止时间的活跃任务标记为失败。

        过期任务的处理：
        1. 状态改为 FAILED；
        2. 记录完成时间和失败原因；
        3. 释放分配的无人机；
        4. 增加失败计数。
        """
        for task in self.tasks.values():
            if task.is_active and task.deadline <= now:
                task.status = TaskStatus.FAILED
                task.completed_at = now
                task.terminal_reason = "deadline_expired"
                self._release_task(task, now, completed=False)
                self.metrics.failed_tasks += 1

    def _release_terminal_assignments(self, now: float) -> None:
        """释放已终止任务（非活跃）的无人机分配。

        在任务被标记为终止（完成/失败/取消）后，其已分配的无人机可能
        尚未被释放。此方法确保所有非活跃任务的分配被清除。

        Parameters:
            now: 当前时间戳。
        """
        for task in self.tasks.values():
            if not task.is_active and task.assigned_roles:
                completed = task.status == TaskStatus.COMPLETED
                self._release_task(task, now, completed=completed)

    def _release_task(self, task: Task, now: float, completed: bool) -> None:
        """释放任务分配的所有无人机。

        处理内容：
        1. 遍历任务已分配的所有无人机；
        2. 若无人机仍在执行该任务：
           a. 若任务完成，增加无人机的完成任务计数；
           b. 生成 RELEASE 命令并加入待发送队列；
           c. 清除无人机的任务分配状态（任务 ID、角色、分配起始时间）；
        3. 清空任务的已分配角色映射和核心成员集合；
        4. 重置任务的执行进度。

        Parameters:
            task: 要释放的任务。
            now: 当前时间戳。
            completed: 任务是否成功完成（影响无人机完成计数）。
        """
        for drone_id in list(task.assigned_roles):
            drone = self.drones.get(drone_id)
            if drone is None or drone.current_task_id != task.task_id:
                continue  # 无人机不存在或已不在执行该任务
            if completed:
                drone.completed_task_count += 1  # 完成计数+1
            # 生成释放命令
            self._pending_commands.append(
                DroneCommand(drone_id=drone_id, command=CommandType.RELEASE)
            )
            self.metrics.release_count += 1
            # 清除无人机分配状态
            drone.current_task_id = None
            drone.current_role = None
            drone.assignment_started_at = None
        # 清空任务分配信息
        task.assigned_roles.clear()
        task.core_drone_ids.clear()
        task.execution_progress_seconds = 0.0

    def _period_elapsed(self, now: float) -> bool:
        """判断是否已过周期性重分配间隔。

        若从未重分配过（``last_replan_at`` 为 None）或距上次重分配
        超过 ``replanning_period``，返回 True。

        这确保即使没有外部事件触发，系统也会定期重新评估分配方案。
        """
        return (
            self.last_replan_at is None
            or now - self.last_replan_at >= self.config.replanning_period
        )

    def _accrue_time_metrics(self, now: float) -> None:
        """累计时间相关的性能指标。

        在每次时间推进时调用，计算自上次调用以来的时间差，
        并累计：
        - 总闲置无人机时间 = 时间差 × 闲置无人机数；
        - 总未满足任务时间 = 时间差 × 未满足任务数。

        这些指标反映了系统资源利用效率和任务覆盖效果。
        """
        if self._metrics_time is None:
            # 首次调用：只记录时间，不累计
            self._metrics_time = now
            return
        elapsed = max(0.0, now - self._metrics_time)
        if elapsed == 0:
            return
        # 累计闲置无人机时间
        self.metrics.total_idle_drone_time += elapsed * sum(
            drone.available and drone.current_task_id is None
            for drone in self.drones.values()
        )
        # 累计未满足任务时间
        self.metrics.total_unmet_task_time += elapsed * sum(
            task.is_active and not task.is_satisfied
            for task in self.tasks.values()
        )
        self._metrics_time = now

    def _record_protection_breaches(self) -> None:
        """记录保护区突破事件。

        当活跃的、未被摧毁/控制的敌方编队进入保护区
        （protected_radius 范围内）时，记录突破事件。

        每个编队只记录一次（通过 ``_breached_groups`` 集合去重），
        突破计数计入 ``protection_breach_count`` 指标。
        """
        for group in self.groups.values():
            if (
                group.active                         # 编队活跃
                and not group.neutralized            # 未被摧毁
                and not group.controlled             # 未被控制
                and group.distance_to(self.config.protected_center)
                <= self.config.protected_radius       # 在保护区内
                and group.group_id not in self._breached_groups  # 未记录过
            ):
                self._breached_groups.add(group.group_id)
                self.metrics.protection_breach_count += 1
