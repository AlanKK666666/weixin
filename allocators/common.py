"""分配问题抽象模块 —— 任务分配系统的心脏。

本模块定义了 ``AllocationProblem``（分配问题抽象），它是所有分配器（贪心、精确、
粒子群）的统一输入接口。核心内容包括：

1. **ETA 计算**：无人机到达任务目标的预估时间。其中打击任务需要求解二次方程
   来计算拦截时间（见 ``_strike_intercept_eta``）。
2. **可行性判断**：无人机是否能在任务截止时间内到达。
3. **核心成员保护**：已被指定为任务"核心成员"的无人机不会轻易被抢占，除非
   满足严格的优先级条件（见 ``can_preempt_core``）。
4. **抢占规则**：优先级链条——高响应模式 + 高优先级的任务才能抢占核心成员。
5. **驻留锁定**：刚被分配到新任务的无人机在最小驻留时间内不可被重新分配。
6. **代价函数**：综合 ETA、切换惩罚、已完成任务负载等因素的分配代价。
7. **三级字典序目标函数**：unmet_risk → 完成效用/时间代价 → 操作代价，
   依次最小化。
8. **角色匹配**：在构建分配方案时，优先保留无人机当前角色以减少切换开销。

此外还提供 ``build_assignments``（将选定的无人机列表转化为结构化分配方案）
和 ``unmet_tasks``（识别未被满足的任务及原因）等工具函数。
"""

from __future__ import annotations

from dataclasses import dataclass
from math import inf, sqrt

from ..config import AllocationConfig
from ..models import (
    Assignment,
    CommandType,
    DroneState,
    EnemyGroup,
    Task,
    UnmetTask,
)


@dataclass(frozen=True)
class AllocationProblem:
    """分配问题抽象——封装某一次重分配决策所需的全部上下文。

    该对象是不可变的（``frozen=True``），确保在分配器求解过程中不会被意外修改。

    Attributes:
        drones: 当前所有无人机的状态字典，键为无人机 ID。
        tasks: 当前所有任务的字典，键为任务 ID。
        groups: 当前所有敌方编队的字典，键为编队 ID。
        now: 当前仿真时间戳。
        reason: 触发本次重分配的原因字符串（如 ``"periodic_check"``、``"strike_completed"`` 等）。
        config: 分配相关的全局配置参数。
    """

    drones: dict[str, DroneState]
    tasks: dict[str, Task]
    groups: dict[str, EnemyGroup]
    now: float
    reason: str
    config: AllocationConfig

    @property
    def active_tasks(self) -> list[Task]:
        """返回当前活跃且有效的任务列表，按优先级降序、截止时间升序排列。

        筛选条件：
        - 任务处于活跃状态（``is_active``）；
        - 任务对应的敌方编队仍然存在（``group_id`` 在 ``groups`` 中）；
        - 任务截止时间尚未过期（``deadline > now``）。

        排序规则：优先级高的在前（``-task.priority``），同优先级截止时间早的在前，
        最后按任务 ID 确保排序稳定。这个排序决定了贪心分配器处理任务的顺序。
        """
        return sorted(
            (
                task
                for task in self.tasks.values()
                if task.is_active
                and task.group_id in self.groups
                and task.deadline > self.now
            ),
            key=lambda task: (-task.priority, task.deadline, task.task_id),
        )

    # ──────────────────────────────────────────────────────────────
    #  ETA（预估到达时间）计算
    # ──────────────────────────────────────────────────────────────

    def eta(self, drone: DroneState, task: Task) -> float:
        """计算无人机到达任务目标位置的预估时间（ETA, Estimated Time of Arrival）。

        对于 **打击任务**（strike），无人机不需要到达敌方编队的精确位置，
        只需进入打击效果半径范围内即可开火，因此调用 ``_strike_intercept_eta``
        求解拦截时间。

        对于 **追踪/捕获任务**（track/capture），无人机需要到达敌方编队的
        当前位置，直接调用 ``drone.eta_to`` 计算直线飞行时间。

        Returns:
            预估到达时间（秒）。若无法到达则返回 ``inf``。
        """
        if task.mode.value == "strike":
            return self._strike_intercept_eta(drone, task)
        return drone.eta_to(self.groups[task.group_id].position)

    def _strike_intercept_eta(self, drone: DroneState, task: Task) -> float:
        """计算打击任务的拦截时间。

        **问题建模**：敌方编队以速度 **v_g** 移动，无人机以速度 **v_d** 飞行。
        无人机不需要到达编队精确位置，只需进入打击效果半径 ``radius`` 范围内
        即可开火。因此这是一个"追击-拦截"问题：求最早时间 t，使得无人机与
        编队之间的距离 ≤ radius。

        **数学推导**：
        设无人机初始位置为 P_d，编队初始位置为 P_g，相对位置向量为
        ΔP = P_g - P_d = (relative_x, relative_y)。

        在时间 t 后：
        - 编队位置：P_g + v_g * t
        - 无人机位置：P_d + v_d * t（假设无人机朝编队方向直线飞行）

        距离方程：|ΔP + (v_g - v_d) * t|² = radius²

        展开得到关于 t 的一元二次方程：

            a*t² + b*t + c = 0

        其中：
        - ``c`` = |ΔP|² - radius²（初始距离平方减去半径平方）
        - ``a`` = |v_g|² - |v_d|²（编队速度平方减去无人机速度平方）
        - ``b`` = 2 * (ΔP · v_g - radius * |v_d|)

        注意：``b`` 中的 ``- radius * speed`` 项是对无人机需飞入半径范围的近似。

        Returns:
            最早的非负实数解（拦截时间）。无解时返回 ``inf``。
        """
        group = self.groups[task.group_id]
        # 相对位置向量 ΔP = P_g - P_d
        relative_x = group.position[0] - drone.position[0]
        relative_y = group.position[1] - drone.position[1]
        # 打击效果半径——无人机进入此范围即可开火
        radius = self.config.strike_effect_radius
        # 无人机的有效飞行速度
        speed = drone.effective_speed
        # c = |ΔP|² - radius²：若 c ≤ 0，说明无人机已在打击范围内，无需飞行
        c = relative_x * relative_x + relative_y * relative_y - radius * radius
        if c <= 0:
            return 0.0
        # a = |v_g|² - |v_d|²：编队速度与无人机速度平方之差
        a = (
            group.velocity[0] * group.velocity[0]
            + group.velocity[1] * group.velocity[1]
            - speed * speed
        )
        # b = 2 * (ΔP · v_g - radius * |v_d|)
        b = 2.0 * (
            relative_x * group.velocity[0]
            + relative_y * group.velocity[1]
            - radius * speed
        )
        # 退化情况：a ≈ 0 时（编队速度与无人机速度大小相当），方程退化为线性
        # b*t + c = 0 → t = -c / b
        if abs(a) <= 1e-12:
            # b ≥ 0 意味着编队在远离或匀速远离，无人机追不上 → 无解
            return float("inf") if b >= 0 else max(0.0, -c / b)
        # 判别式 Δ = b² - 4ac
        discriminant = b * b - 4.0 * a * c
        if discriminant < 0:
            # 判别式 < 0：无实数解，无人机无法在当前速度下拦截编队
            return float("inf")
        root = sqrt(discriminant)
        # 求两个根，取最早的非负解（最早拦截时间）
        candidates = [
            value
            for value in ((-b - root) / (2.0 * a), (-b + root) / (2.0 * a))
            if value >= 0
        ]
        return min(candidates, default=float("inf"))

    # ──────────────────────────────────────────────────────────────
    #  可行性判断
    # ──────────────────────────────────────────────────────────────

    def feasible(self, drone: DroneState, task: Task) -> bool:
        """判断无人机执行该任务是否"可行"。

        可行需同时满足：
        1. 无人机当前可用（``drone.available``）——未被禁用或维修中；
        2. ETA 不超过剩余时间窗口（``task.deadline - now``）——能在截止前到达。

        注意 ``max(0.0, ...)`` 防止截止时间已过时出现负的剩余时间。
        """
        return (
            drone.available
            and self.eta(drone, task) <= max(0.0, task.deadline - self.now)
        )

    # ──────────────────────────────────────────────────────────────
    #  核心成员保护与抢占规则
    # ──────────────────────────────────────────────────────────────

    def is_core_member(self, drone: DroneState) -> bool:
        """判断无人机是否是某个任务的"核心成员"。

        核心成员是指已被指定为某任务最低需求人数之内的无人机，它们承担了
        该任务能否执行的关键职责。核心成员受到保护——不会被低优先级任务抢占。

        判断逻辑：无人机当前有正在执行的任务，且其 ID 在该任务的核心成员集合中。
        """
        task = self.tasks.get(drone.current_task_id or "")
        return bool(task and drone.drone_id in task.core_drone_ids)

    @staticmethod
    def mode_rank(task: Task) -> int:
        """返回任务的响应模式等级。

        响应模式等级反映了响应的"激烈程度"：
        - ``track``（追踪）= 0：最温和，仅跟踪监视；
        - ``capture``（捕获）= 1：中等，需要近距离接触；
        - ``strike``（打击）= 2：最激烈，直接摧毁目标。

        等级越高的任务拥有越高的抢占权限——即打击任务可以抢占捕获任务的
        核心成员，但反之不行。
        """
        return {
            "track": 0,
            "capture": 1,
            "strike": 2,
        }[task.mode.value]

    def can_preempt_core(self, drone: DroneState, target_task: Task) -> bool:
        """判断目标任务是否可以抢占该无人机的当前任务（当前任务的核心成员位置）。

        **抢占规则的优先级链条**：

        以下情况允许抢占（返回 True）：
        1. 无人机当前没有任务（``source is None``）——无需抢占；
        2. 当前任务已不活跃——任务已结束，可自由分配；
        3. 目标任务就是当前任务——不涉及抢占；
        4. 无人机不是当前任务的核心成员——非核心成员可被自由调度。

        若以上均不满足（即无人机是当前活跃任务的核心成员），则只有当
        **同时满足**以下两个条件时才允许抢占：
        - 目标任务的响应模式等级 **严格高于** 当前任务（如 strike > capture）；
        - 目标任务的优先级 **严格高于** 当前任务。

        这条链条确保了：只有更紧急、更激烈的响应才能打断正在执行的核心任务。
        """
        source = self.tasks.get(drone.current_task_id or "")
        if (
            source is None                          # 无当前任务
            or not source.is_active                 # 当前任务已结束
            or source.task_id == target_task.task_id  # 同一任务，无需抢占
            or drone.drone_id not in source.core_drone_ids  # 非核心成员
        ):
            return True
        # 是核心成员：需要同时满足"更高响应模式"和"更高优先级"才能抢占
        return (
            self.mode_rank(target_task) > self.mode_rank(source)
            and target_task.priority > source.priority
        )

    def assignment_allowed(self, drone: DroneState, target_task: Task) -> bool:
        """判断是否允许将无人机分配到目标任务——综合所有约束的最终判据。

        检查链条（按顺序短路返回）：
        1. **可行性**：``feasible()``——ETA 在截止时间内；
        2. **驻留锁定**：若无人机已被分配到其他任务且处于最小驻留期内，禁止切换；
        3. **核心成员保护**：若无人机是当前任务的核心成员，检查 ``can_preempt_core()``
           是否允许抢占。

        Returns:
            True 表示可以分配，False 表示被约束阻止。
        """
        # 1. 可行性检查
        if not self.feasible(drone, target_task):
            return False
        # 2. 驻留锁定检查：无人机刚被分配到其他任务且尚未度过最小驻留期
        if (
            drone.current_task_id not in (None, target_task.task_id)
            and self.dwell_locked(drone)
        ):
            return False
        # 3. 核心成员保护检查：核心成员只能被更高模式+更高优先级的任务抢占
        if (
            self.is_core_member(drone)
            and drone.current_task_id != target_task.task_id
            and not self.can_preempt_core(drone, target_task)
        ):
            return False
        return True

    def must_hold_current(self, drone: DroneState) -> bool:
        """判断无人机是否"必须保持当前分配"——不可被移出当前任务。

        返回 True 的情况：
        1. 当前任务仍活跃且无人机处于驻留锁定状态——最小驻留期内不可移动；
        2. 无人机是当前任务的核心成员，且当前没有任何任务能抢占它
           （即不存在满足 ``can_preempt_core`` 的目标任务）。

        这些无人机在分配器中被"锁定"，不会被移出当前任务。
        """
        task = self.tasks.get(drone.current_task_id or "")
        # 当前任务不存在或已结束 → 无需保持
        if task is None or not task.is_active:
            return False
        # 驻留锁定 → 必须保持
        if self.dwell_locked(drone):
            return True
        # 非核心成员 → 可以被自由调度
        if not self.is_core_member(drone):
            return False
        # 核心成员：检查是否有任何活跃任务能抢占它
        # 如果没有任何任务能抢占，则必须保持当前分配
        return not any(
            self.can_preempt_core(drone, target)
            for target in self.active_tasks
            if target.task_id != task.task_id
        )

    def can_idle(self, drone: DroneState) -> bool:
        """判断无人机是否允许空闲（不被分配任何任务）。

        核心成员不允许空闲——它们必须留在当前任务中。非核心成员可以空闲。
        """
        return not self.is_core_member(drone)

    # ──────────────────────────────────────────────────────────────
    #  打击任务驻留时间与完成时间估算
    # ──────────────────────────────────────────────────────────────

    def strike_dwell_time(self, task: Task, coalition_size: int) -> float:
        """计算打击任务在给定联盟规模下的"驻留时间"（开火持续时间）。

        联盟规模越大，火力越猛，驻留时间越短。具体公式：

            dwell = max(min_dwell, base_dwell / (advantage ^ exponent))

        其中 ``advantage = coalition_size / min_agents`` 表示兵力优势比。

        - ``base_dwell``：基准驻留时间（单人最小联盟时的驻留时间）；
        - ``exponent``：优势衰减指数，控制规模收益递减的速度；
        - ``min_dwell``：最小驻留时间下限，防止无限缩短。

        若联盟人数不足最低需求，返回 ``inf``（无法执行）。
        """
        minimum = task.requirement.min_agents
        if coalition_size < minimum:
            return inf
        # 兵力优势比：实际人数 / 最低需求人数
        advantage = coalition_size / minimum
        # 按指数衰减缩短驻留时间
        scaled = self.config.strike_dwell_time / (
            advantage ** self.config.strike_advantage_exponent
        )
        # 不低于最小驻留时间
        return max(self.config.strike_min_dwell_time, scaled)

    def estimated_completion_time(
        self,
        task: Task,
        drone_ids: list[str] | tuple[str, ...],
    ) -> float:
        """估算任务在给定无人机联盟下的"完成时间"。

        对于 **打击任务**：
        - 联盟中每多一架无人机，驻留时间可能缩短；
        - 遍历所有可行的联盟规模（从 min_agents 到实际人数），
         计算每种规模下的完成时间 = 最后到达者的 ETA + 驻留时间；
        - 取所有方案中最小的完成时间。
        - 驻留时间需要扣除已执行的进度时间 ``execution_progress_seconds``。

        对于 **追踪/捕获任务**：
        - 完成时间 = 第 min_agents 个到达者的 ETA（即凑齐最低人数的时间）。

        若联盟人数不足最低需求，返回 ``inf``。
        """
        minimum = task.requirement.min_agents
        if len(drone_ids) < minimum:
            return inf
        # 按 ETA 升序排列所有联盟成员的到达时间
        arrivals = sorted(
            self.eta(self.drones[drone_id], task)
            for drone_id in drone_ids
        )
        if task.mode.value == "strike":
            # 打击任务：遍历不同联盟规模，找最优完成时间
            estimates = []
            for coalition_size in range(minimum, len(arrivals) + 1):
                # 驻留时间随联盟规模增大而缩短，扣除已执行进度
                dwell = max(
                    0.0,
                    self.strike_dwell_time(task, coalition_size)
                    - task.execution_progress_seconds,
                )
                # 完成时间 = 第 coalition_size 个到达者的 ETA + 驻留时间
                # （因为需要 coalition_size 架无人机都到达后才能以该规模开火）
                estimates.append(arrivals[coalition_size - 1] + dwell)
            return min(estimates)
        # 非打击任务：第 minimum 个到达者到达即满足最低人数，任务可开始执行
        return arrivals[minimum - 1]

    def time_to_protected_area(self, task: Task) -> float:
        """计算任务对应的敌方编队到达保护区域的剩余时间。

        这是任务"安全裕度"的关键指标——如果编队很快就会进入保护区域，
        则该任务的紧迫性极高。

        保护区域以 ``protected_center`` 为圆心、``protected_radius`` 为半径。
        """
        group = self.groups[task.group_id]
        return group.time_to_radius(
            self.config.protected_center,
            self.config.protected_radius,
        )

    def safety_margin(
        self,
        task: Task,
        drone_ids: list[str] | tuple[str, ...],
    ) -> float:
        """计算任务的安全裕度 = 编队到达保护区的时间 - 任务预估完成时间。

        - 正值：有裕度，任务能在编队侵入保护区前完成；
        - 负值：无裕度，编队将在任务完成前侵入保护区——这在目标函数中
          会被计入为额外的未满足风险。
        """
        return self.time_to_protected_area(task) - self.estimated_completion_time(
            task,
            drone_ids,
        )

    def optional_completion_gain(
        self,
        task: Task,
        current_ids: list[str],
        candidate_id: str,
    ) -> float:
        """计算加入一个候选无人机后，打击任务完成时间的改善量（增益）。

        增益 = 加入前完成时间 - 加入后完成时间。
        增益越大，说明该候选无人机对缩短任务完成时间的贡献越大。

        仅对打击任务有意义（因为只有打击任务的完成时间随联盟规模变化）。
        """
        if task.mode.value != "strike":
            return 0.0
        before = self.estimated_completion_time(task, current_ids)
        after = self.estimated_completion_time(
            task,
            [*current_ids, candidate_id],
        )
        return before - after

    def optional_agent_beneficial(
        self,
        task: Task,
        current_ids: list[str],
        candidate_id: str,
    ) -> bool:
        """判断向已满足最低人数的任务添加一个可选无人机是否有益。

        对于 **非打击任务**：只要未达到最大人数限制就允许添加（简单策略）。

        对于 **打击任务**：只有当添加后完成时间改善量 ≥ ``optional_min_completion_gain``
        （配置的最小增益阈值）时才认为有益。这防止了"凑数"行为——
        添加一个对缩短完成时间几乎没有贡献的无人机会浪费资源。
        """
        if task.mode.value != "strike":
            return len(current_ids) < task.requirement.max_agents
        return (
            len(current_ids) >= task.requirement.min_agents
            and self.optional_completion_gain(task, current_ids, candidate_id)
            >= self.config.optional_min_completion_gain
        )

    def execution_rank(self, drone: DroneState, task: Task) -> tuple[float, float, str]:
        """计算无人机在某任务中的"执行优先级排序键"。

        排序键为三元组 ``(continuity, eta, drone_id)``：
        - ``continuity``：连续性指标。若无人机已是该任务的核心成员则为 0.0（优先保留），
          否则为 1.0（次选）；
        - ``eta``：到达时间，越短越优先；
        - ``drone_id``：仅用于保证排序的确定性。

        核心思想：**优先保留已有核心成员，其次选择到达最快的无人机**。
        """
        continuity = (
            0.0
            if drone.drone_id in task.core_drone_ids
            else 1.0
        )
        return (continuity, self.eta(drone, task), drone.drone_id)

    # ──────────────────────────────────────────────────────────────
    #  驻留锁定
    # ──────────────────────────────────────────────────────────────

    def dwell_locked(self, drone: DroneState) -> bool:
        """判断无人机是否处于"驻留锁定"状态。

        驻留锁定的目的是防止"任务抖动"——无人机刚被分配到某任务就被频繁切换。

        锁定条件（需全部满足）：
        1. 无人机有当前任务（``current_task_id`` 不为 None）；
        2. 无人机有分配起始时间（``assignment_started_at`` 不为 None）；
        3. 当前任务仍活跃；
        4. 从分配起始到现在的时间差 < ``minimum_dwell_time``（配置的最小驻留时间）。
        """
        if drone.current_task_id is None or drone.assignment_started_at is None:
            return False
        task = self.tasks.get(drone.current_task_id)
        return bool(
            task
            and task.is_active
            and self.now - drone.assignment_started_at < self.config.minimum_dwell_time
        )

    # ──────────────────────────────────────────────────────────────
    #  分配代价函数
    # ──────────────────────────────────────────────────────────────

    def assignment_cost(self, drone: DroneState, task: Task) -> float:
        """计算将无人机分配到某任务的综合代价。

        代价由以下部分累加：

        1. **ETA 代价**：到达时间，越短越好；
        2. **切换惩罚**：若无人机从其他任务切换过来（非首次分配、非保持当前任务），
           加上固定的切换惩罚值 ``switching_penalty``；
        3. **执行进度损失**：若切换源任务已有执行进度，按进度的 5 倍加权惩罚，
           避免浪费已投入的执行时间；
        4. **负载均衡**：按无人机已完成任务数的 5% 加权，避免过度使用同一架无人机
           （实现隐式的负载均衡）。

        Returns:
            综合代价值，越小越优。
        """
        # 基础代价：ETA
        cost = self.eta(drone, task)
        if drone.current_task_id not in (None, task.task_id):
            # 切换代价：固定惩罚
            cost += self.config.switching_penalty
            source = self.tasks.get(drone.current_task_id or "")
            if source is not None:
                # 执行进度损失：源任务已执行时间 × 5（浪费的执行投入）
                cost += 5.0 * source.execution_progress_seconds
        # 负载均衡：已完成任务越多，代价越高（5% 权重）
        cost += 0.05 * drone.completed_task_count
        return cost


# ──────────────────────────────────────────────────────────────
#  命令类型决策
# ──────────────────────────────────────────────────────────────

def command_for(drone: DroneState, task_id: str) -> CommandType:
    """根据无人机当前状态决定应该发送的命令类型。

    - ``HOLD``：无人机已在执行该任务 → 保持现状；
    - ``ASSIGN``：无人机当前空闲 → 新分配；
    - ``REASSIGN``：无人机在执行其他任务 → 重新分配（切换任务）。
    """
    if drone.current_task_id == task_id:
        return CommandType.HOLD
    if drone.current_task_id is None:
        return CommandType.ASSIGN
    return CommandType.REASSIGN


# ──────────────────────────────────────────────────────────────
#  分配方案构建
# ──────────────────────────────────────────────────────────────

def build_assignments(
    problem: AllocationProblem,
    selected: dict[str, list[str]],
) -> list[Assignment]:
    """将选定的"任务→无人机列表"映射转化为结构化的分配方案列表。

    处理流程：
    1. 遍历所有活跃任务（按优先级排序）；
    2. 对每个任务执行**角色匹配**：
       a. **保留现有角色**：若无人机已在执行该任务且角色有效且未被占用，优先保留；
       b. **分配剩余角色**：将剩余角色按 ETA 排序分配给未获角色的无人机；
    3. 为每架无人机构建 ``Assignment`` 对象，包含 ETA、命令类型、计划时间等。

    角色匹配的核心思想是减少角色切换带来的开销，同时确保每个角色只被分配一次。
    """
    assignments: list[Assignment] = []
    for task in problem.active_tasks:
        drone_ids = selected.get(task.task_id, [])
        if not drone_ids:
            continue

        # 角色匹配：获取该任务所需的所有角色列表
        roles = list(task.requirement.roles)
        role_by_drone: dict[str, str] = {}   # 无人机 ID → 角色
        used_roles: set[str] = set()          # 已被占用的角色集合

        # 第一步：优先保留已在执行该任务的无人机的当前角色
        for drone_id in drone_ids:
            drone = problem.drones[drone_id]
            if (
                drone.current_task_id == task.task_id          # 已在该任务中
                and drone.current_role in roles                # 当前角色有效
                and drone.current_role not in used_roles        # 角色未被占用
            ):
                role_by_drone[drone_id] = drone.current_role
                used_roles.add(drone.current_role)

        # 第二步：为剩余无人机分配剩余角色
        # 剩余角色 = 所需角色中未被第一步占用的
        remaining_roles = [role for role in roles if role not in used_roles]
        # 剩余无人机按 ETA 升序排列，ETA 短的优先获得角色
        remaining_drones = sorted(
            (drone_id for drone_id in drone_ids if drone_id not in role_by_drone),
            key=lambda drone_id: (
                problem.eta(problem.drones[drone_id], task),
                drone_id,
            ),
        )
        # 按顺序配对（zip 会自动截断到较短的一方）
        for drone_id, role in zip(remaining_drones, remaining_roles):
            role_by_drone[drone_id] = role

        # 第三步：为每个无人机构建 Assignment 对象（按 ID 排序保证确定性）
        for drone_id in sorted(drone_ids):
            drone = problem.drones[drone_id]
            assignments.append(
                Assignment(
                    drone_id=drone_id,
                    task_id=task.task_id,
                    role=role_by_drone[drone_id],
                    eta=problem.eta(drone, task),
                    command=command_for(drone, task.task_id),
                    planned_start=problem.now,
                    planned_deadline=task.deadline,
                )
            )
    return assignments


# ──────────────────────────────────────────────────────────────
#  未满足任务识别
# ──────────────────────────────────────────────────────────────

def unmet_tasks(
    problem: AllocationProblem,
    selected: dict[str, list[str]],
) -> list[UnmetTask]:
    """识别分配方案中未被满足（分配人数不足）的任务及其原因。

    对每个活跃任务，若分配的无人机数量 < 最低需求人数，则标记为未满足。

    未满足原因分为两类：
    - ``insufficient_feasible_drones``：全局可用且可行的无人机总数都不够
      ——属于资源绝对不足，无法通过优化算法解决；
    - ``lower_global_priority``：可行无人机总数足够，但因为本任务优先级较低
      被其他任务占用了资源——可通过提高优先级或增加无人机来缓解。
    """
    result: list[UnmetTask] = []
    for task in problem.active_tasks:
        count = len(selected.get(task.task_id, []))
        if count < task.requirement.min_agents:
            # 统计全局有多少无人机对该任务可行
            feasible_count = sum(
                problem.feasible(drone, task)
                for drone in problem.drones.values()
            )
            # 判断未满足原因
            reason = (
                "insufficient_feasible_drones"
                if feasible_count < task.requirement.min_agents
                else "lower_global_priority"
            )
            result.append(
                UnmetTask(
                    task_id=task.task_id,
                    required=task.requirement.min_agents,
                    assigned=count,
                    priority=task.priority,
                    reason=reason,
                )
            )
    return result


# ──────────────────────────────────────────────────────────────
#  三级字典序目标函数
# ──────────────────────────────────────────────────────────────────────

def objective_for(
    problem: AllocationProblem,
    selected: dict[str, list[str]],
) -> tuple[float, float, float]:
    """计算分配方案的三级字典序目标函数值。

    **三级字典序目标函数结构**（依次最小化）：

    **第一级：未满足风险 (unmet_risk)**
    - 未满足需求的任务带来的风险，按优先级加权：``priority * shortfall``；
    - 对打击任务，若安全裕度为负（编队将在任务完成前侵入保护区），
      额外加上 ``priority * max(0, -margin)`` 的风险。
    - 这一级最重要——确保高优先级任务被满足是首要目标。

    **第二级：负完成效用 + 完成时间代价 (-completion_utility + completion_time_cost)**
    - ``completion_utility``：满足最低需求后的效用，按优先级加权，
      额外成员对非打击任务也有边际效用奖励；
    - ``completion_time_cost``：完成时间 × 0.001 × 优先级，鼓励更快完成；
    - 取负效用是因为我们最小化目标函数，而效用应最大化。
    - 这一级在第一级相同时，偏好"高效用、快完成"的方案。

    **第三级：操作代价 (operating_cost)**
    - 所有已分配无人机的 ``assignment_cost`` 之和；
    - 加上空闲无人机的闲置代价 ``idle_cost × 闲置数量``。
    - 这一级在前两级相同时，偏好"低切换、低负载、少闲置"的方案。

    Returns:
        三元组 ``(unmet_risk, -completion_utility + completion_time_cost, operating_cost)``，
        按字典序比较——第一级小的优先，第一级相同则比第二级，以此类推。
    """
    unmet_risk = 0.0                # 第一级：未满足风险
    completion_utility = 0.0        # 完成效用（将在第二级中取负）
    operating_cost = 0.0            # 第三级：操作代价
    completion_time_cost = 0.0      # 完成时间代价（第二级的一部分）
    assigned_drones: set[str] = set()  # 已分配的无人机集合（用于统计闲置数）

    for task in problem.active_tasks:
        drone_ids = selected.get(task.task_id, [])
        count = len(drone_ids)
        # 人数缺口 = max(0, 最低需求 - 实际分配数)
        shortfall = max(0, task.requirement.min_agents - count)
        # 第一级：未满足风险 = 优先级 × 人数缺口
        unmet_risk += task.priority * shortfall

        if count >= task.requirement.min_agents:
            # 任务已满足最低人数：计算完成效用
            # 额外成员的边际效用奖励（打击=0，捕获=0.04，追踪=0.01）
            optional_reward = {
                "strike": 0.0,
                "capture": 0.04,
                "track": 0.01,
            }[task.mode.value]
            # 效用 = 优先级 × (1 + 边际效用 × 额外人数)
            completion_utility += task.priority * (
                1.0
                + optional_reward * (count - task.requirement.min_agents)
            )
            # 完成时间代价 = 0.001 × 优先级 × 完成时间
            completion_time = problem.estimated_completion_time(task, drone_ids)
            completion_time_cost += 0.001 * task.priority * completion_time
            # 打击任务：检查安全裕度，负裕度计入未满足风险
            if task.mode.value == "strike":
                margin = problem.safety_margin(task, drone_ids)
                unmet_risk += task.priority * max(0.0, -margin)

        # 累加每架无人机的操作代价
        for drone_id in drone_ids:
            assigned_drones.add(drone_id)
            operating_cost += problem.assignment_cost(problem.drones[drone_id], task)

    # 空闲无人机代价：每个可用但未被分配的无人机产生闲置代价
    operating_cost += problem.config.idle_cost * sum(
        drone.available and drone.drone_id not in assigned_drones
        for drone in problem.drones.values()
    )
    # 返回三级字典序目标函数值
    return (
        unmet_risk,
        -completion_utility + completion_time_cost,
        operating_cost,
    )
