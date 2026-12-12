"""改进粒子群分配器模块 —— 基于粒子群优化的大规模任务分配。

本模块实现了 ``ImprovedParticleSwarmAllocator``，一种针对离散任务分配问题
改进的连续粒子群优化（PSO）算法。相比贪心分配器的局部最优和精确分配器
的指数复杂度，PSO 在求解质量和时间开销之间取得了平衡。

**核心流程**：

1. **粒子编码**：每个粒子的 position 是一个连续实数向量，
   每个维度对应一架空闲无人机，值域 [0, 任务数]。
   解码时通过四舍五入将连续值映射到离散的任务索引（0 = 空闲，1..N = 第 N 个任务）。

2. **贪心播种**：初始种群中包含一个由贪心分配器生成的解作为种子粒子，
   使搜索从一个高质量的起点开始，加速收敛。

3. **非线性惯性衰减**：惯性权重 w 随迭代进度非线性衰减：

       w = w_start × (1 - progress)² + w_end × (1 - (1 - progress)²)

   其中 ``progress = iter / (total_iters - 1)``。
   前期惯性大（全局探索），后期惯性小（局部开发）。
   使用平方衰减使前期探索阶段更长，后期开发更精细。

4. **解码与修复**：连续位置 → 离散任务分配后，可能产生非法方案
  （人数超限、同步窗口冲突、不足最低需求等）。``_decode_and_repair``
   方法负责将原始解码结果修复为合法方案：
   a. 按任务优先级排序处理解码后的分配提案；
   b. 检查最大人数、同步窗口等约束；
   c. 将未分配的核心成员恢复到源任务；
   d. 用最低代价的空闲无人机修复人数不足的任务联盟；
   e. 剪除对缩短完成时间无贡献的可选成员。

5. **停滞变异**：若全局最优解连续若干代未改善（停滞），
   将变异概率提高 3 倍（上限 50%），注入随机性以跳出局部最优。
"""

from __future__ import annotations

from dataclasses import dataclass
from math import floor
import random
from time import perf_counter

from ..config import PsoConfig
from ..models import AllocationPlan, Task
from .common import (
    AllocationProblem,
    build_assignments,
    objective_for,
    unmet_tasks,
)
from .greedy import GreedyAllocator


@dataclass
class _Particle:
    """粒子群优化中的单个粒子。

    Attributes:
        position: 当前位置向量（连续实数），每个维度对应一架空闲无人机。
                  值域 [0, 任务数]，解码时映射到离散任务索引。
        velocity: 速度向量，控制位置更新的方向和步长。
        best_position: 该粒子历史最优位置。
        best_objective: 该粒子历史最优目标函数值（三级字典序元组）。
    """

    position: list[float]
    velocity: list[float]
    best_position: list[float]
    best_objective: tuple[float, float, float]


class ImprovedParticleSwarmAllocator:
    """离散 PSO 分配器，集成贪心播种、解码修复和停滞变异。"""

    name = "pso"

    def __init__(self, config: PsoConfig | None = None) -> None:
        """初始化 PSO 分配器。

        Parameters:
            config: PSO 参数配置。若为 None 则使用默认配置。
        """
        self.config = config or PsoConfig()
        # 分配计数器，用于为每次分配生成不同的随机种子（保证可复现性同时避免完全相同）
        self._allocation_count = 0

    def allocate(self, problem: AllocationProblem) -> AllocationPlan:
        """执行 PSO 分配，返回近似最优分配方案。

        Parameters:
            problem: 分配问题抽象。

        Returns:
            PSO 搜索到的最优分配方案。
        """
        started = perf_counter()
        tasks = problem.active_tasks
        # 第一步：确定锁定分配和空闲无人机列表
        # 锁定分配 = 必须保持当前分配的无人机（不参与 PSO 搜索）
        selected, free_drone_ids = self._locked_assignments(problem, tasks)
        # 若无活跃任务或无空闲无人机，直接返回当前分配
        if not tasks or not free_drone_ids:
            return self._make_plan(problem, selected, started)

        # 任务索引映射：任务 ID → 位置编码中的整数索引（1-based，0 表示空闲）
        task_index = {
            task.task_id: index for index, task in enumerate(tasks, start=1)
        }
        # 创建随机数生成器，种子随分配次数变化（可复现且每次不同）
        random_generator = random.Random(
            self.config.seed + 1009 * self._allocation_count
        )
        self._allocation_count += 1

        # 第二步：初始化粒子群
        particles = self._initialize_particles(
            problem,
            tasks,
            selected,
            free_drone_ids,
            task_index,
            random_generator,
        )
        # 从所有粒子的历史最优中选择全局最优
        global_best = min(
            particles,
            key=lambda particle: particle.best_objective,
        )
        global_position = list(global_best.best_position)       # 全局最优位置
        global_objective = global_best.best_objective            # 全局最优目标值
        stagnant_iterations = 0  # 停滞计数器（连续未改善的迭代次数）

        # 第三步：PSO 主循环
        for iteration in range(self.config.iterations):
            # 迭代进度 [0, 1]：0 = 开始，1 = 结束
            progress = iteration / max(1, self.config.iterations - 1)
            # ─── 非线性惯性权重衰减 ───
            # w = w_start × (1-progress)² + w_end × (1-(1-progress)²)
            # 前期 (progress→0)：w ≈ w_start，惯性大，侧重全局探索
            # 后期 (progress→1)：w ≈ w_end，惯性小，侧重局部开发
            # 平方衰减使探索阶段持续更长，开发阶段加速收敛
            inertia = (
                self.config.inertia_start * (1.0 - progress) ** 2
                + self.config.inertia_end * (1.0 - (1.0 - progress) ** 2)
            )
            improved = False  # 本轮是否有改善

            for particle in particles:
                # ─── 速度与位置更新 ───
                # 对每个维度（每架空闲无人机）独立更新
                for dimension in range(len(free_drone_ids)):
                    # 随机因子 r1, r2 ∈ [0, 1]——引入随机性
                    r1 = random_generator.random()
                    r2 = random_generator.random()
                    # PSO 速度更新公式：
                    # v = w×v_old + c1×r1×(pbest - x) + c2×r2×(gbest - x)
                    # - w×v_old：惯性项，保持原有运动方向
                    # - c1×r1×(pbest - x)：认知项，向自身历史最优靠拢
                    # - c2×r2×(gbest - x)：社会项，向全局最优靠拢
                    velocity = (
                        inertia * particle.velocity[dimension]
                        + self.config.cognitive_coefficient
                        * r1
                        * (
                            particle.best_position[dimension]
                            - particle.position[dimension]
                        )
                        + self.config.social_coefficient
                        * r2
                        * (
                            global_position[dimension]
                            - particle.position[dimension]
                        )
                    )
                    # 速度限幅：防止速度过大导致搜索发散
                    limit = self.config.velocity_limit
                    particle.velocity[dimension] = max(-limit, min(limit, velocity))
                    # 位置更新：x = x + v，并限幅到 [0, 任务数]
                    particle.position[dimension] = max(
                        0.0,
                        min(
                            float(len(tasks)),
                            particle.position[dimension]
                            + particle.velocity[dimension],
                        ),
                    )

                # ─── 停滞变异机制 ───
                # 若全局最优连续 N 代未改善，提高变异概率以跳出局部最优
                mutation_probability = self.config.mutation_probability
                if stagnant_iterations >= self.config.stagnation_iterations:
                    # 变异概率 ×3，但不超过 50%
                    mutation_probability = min(0.5, mutation_probability * 3.0)
                # 对每个维度独立判断是否变异
                for dimension in range(len(free_drone_ids)):
                    if random_generator.random() < mutation_probability:
                        # 变异：随机重置位置和速度
                        particle.position[dimension] = random_generator.uniform(
                            0.0,
                            float(len(tasks)),
                        )
                        particle.velocity[dimension] = random_generator.uniform(
                            -self.config.velocity_limit,
                            self.config.velocity_limit,
                        )

                # ─── 解码、修复与评估 ───
                # 将连续位置解码为离散任务分配，并修复为合法方案
                candidate = self._decode_and_repair(
                    problem,
                    tasks,
                    selected,
                    free_drone_ids,
                    particle.position,
                )
                # 计算目标函数值
                objective = objective_for(problem, candidate)
                # 更新粒子历史最优
                if objective < particle.best_objective:
                    particle.best_objective = objective
                    particle.best_position = list(particle.position)
                # 更新全局最优
                if objective < global_objective:
                    global_objective = objective
                    global_position = list(particle.position)
                    improved = True

            # 更新停滞计数器
            stagnant_iterations = 0 if improved else stagnant_iterations + 1

        # 第四步：解码全局最优位置，生成最终分配方案
        best_selected = self._decode_and_repair(
            problem,
            tasks,
            selected,
            free_drone_ids,
            global_position,
        )
        return self._make_plan(problem, best_selected, started)

    def _initialize_particles(
        self,
        problem: AllocationProblem,
        tasks: list[Task],
        locked: dict[str, list[str]],
        free_drone_ids: list[str],
        task_index: dict[str, int],
        random_generator: random.Random,
    ) -> list[_Particle]:
        """初始化粒子群。

        种群构成策略（贪心播种）：
        1. **贪心种子粒子**：运行一次贪心分配器，将其结果编码为一个粒子。
           这确保搜索从一个高质量起点开始，加速收敛；
        2. **全零粒子**：所有维度为 0（全空闲），作为极端参考点；
        3. **随机粒子**：剩余粒子随机生成位置，保证种群多样性。

        每个粒子在创建后立即解码评估，记录初始历史最优。
        """
        positions: list[list[float]] = []

        # 粒子 1：贪心分配器的结果作为种子
        greedy_plan = GreedyAllocator().allocate(problem)
        greedy_by_drone = greedy_plan.by_drone()
        positions.append(
            [
                # 将贪心分配结果编码为连续位置值
                float(
                    task_index.get(
                        greedy_by_drone[drone_id].task_id
                        if drone_id in greedy_by_drone
                        else "",   # 未被贪心分配 → 空闲 → 索引 0
                        0,
                    )
                )
                for drone_id in free_drone_ids
            ]
        )

        # 粒子 2：全零（全空闲）——极端参考点
        positions.append([0.0] * len(free_drone_ids))

        # 粒子 3..N：随机生成
        while len(positions) < self.config.swarm_size:
            position = [
                random_generator.uniform(0.0, float(len(tasks)))
                for _ in free_drone_ids
            ]
            positions.append(position)

        # 为每个位置创建粒子对象，初始速度随机
        particles: list[_Particle] = []
        for position in positions:
            # 初始速度：在 [-velocity_limit, velocity_limit] 范围内随机
            velocity = [
                random_generator.uniform(
                    -self.config.velocity_limit,
                    self.config.velocity_limit,
                )
                for _ in free_drone_ids
            ]
            # 解码并评估初始位置
            selected = self._decode_and_repair(
                problem,
                tasks,
                locked,
                free_drone_ids,
                position,
            )
            objective = objective_for(problem, selected)
            particles.append(
                _Particle(
                    position=list(position),
                    velocity=velocity,
                    best_position=list(position),
                    best_objective=objective,
                )
            )
        return particles

    def _decode_and_repair(
        self,
        problem: AllocationProblem,
        tasks: list[Task],
        locked: dict[str, list[str]],
        free_drone_ids: list[str],
        position: list[float],
    ) -> dict[str, list[str]]:
        """将粒子的连续位置解码为离散任务分配，并修复为合法方案。

        **完整流程**：

        1. **初始化**：从锁定分配开始，构建 selected 和 owner 映射；
        2. **解码**：连续值 → 离散任务索引（四舍五入 + 限幅）；
        3. **提案排序**：按任务优先级降序排列所有解码出的分配提案；
        4. **提案处理**：按优先级顺序尝试将每架无人机分配到解码指定的任务，
           检查约束（人数上限、同步窗口等）；
        5. **核心成员恢复**：未被分配的核心成员恢复到其源任务
           （防止核心成员因粒子编码为 0 而错误地变为空闲）；
        6. **不足联盟修复**：人数不足最低需求的任务，尝试从空闲或盈余任务中
           抽调无人机补充；若仍不足，释放碎片联盟；
        7. **剪除无用可选成员**：对打击任务，移除对缩短完成时间无贡献的额外成员。
        """
        # ─── 步骤 1：初始化，从锁定分配开始 ───
        selected = {
            task_id: list(drone_ids) for task_id, drone_ids in locked.items()
        }
        owner = {
            drone_id: task_id
            for task_id, drone_ids in selected.items()
            for drone_id in drone_ids
        }

        # ─── 步骤 2：解码——连续值 → 离散任务索引 ───
        # 四舍五入并限幅到 [0, len(tasks)]
        # 0 = 空闲，1 = 第 1 个任务，2 = 第 2 个任务，...
        decoded = [
            max(0, min(len(tasks), int(floor(value + 0.5))))
            for value in position
        ]

        # ─── 步骤 3：构建并排序分配提案 ───
        # 提案格式：(负优先级, 代价, 无人机ID, 任务对象)
        # 按负优先级升序 = 优先级降序（高优先级任务先处理）
        proposals: list[tuple[int, float, str, Task]] = []
        for drone_id, task_choice in zip(free_drone_ids, decoded):
            if task_choice == 0:
                continue  # 解码为 0 = 空闲，跳过
            task = tasks[task_choice - 1]  # 1-based → 0-based 索引
            drone = problem.drones[drone_id]
            # 检查分配是否被允许（可行性、驻留锁定、核心成员保护等）
            if not self._assignment_allowed(problem, drone_id, task):
                continue
            proposals.append(
                (
                    -task.priority,                     # 负优先级（升序排序 = 优先级降序）
                    problem.assignment_cost(drone, task),  # 代价（同优先级下代价低的先处理）
                    drone_id,
                    task,
                )
            )

        # ─── 步骤 4：按优先级顺序处理提案 ───
        for _, _, drone_id, task in sorted(proposals):
            if drone_id in owner:
                continue  # 该无人机已被更高优先级任务占用
            current = selected[task.task_id]
            if len(current) >= task.requirement.max_agents:
                continue  # 任务已达人数上限
            # 检查同步窗口约束
            trial = current + [drone_id]
            if not self._sync_window_feasible(problem, task, trial):
                continue
            # 分配成功
            current.append(drone_id)
            owner[drone_id] = task.task_id

        # ─── 步骤 5：核心成员恢复 ───
        # 若一个核心成员的粒子维度被解码为 0（空闲）或分配到了无效任务，
        # 则将其恢复到源任务——核心成员不允许空闲。
        for drone_id in free_drone_ids:
            if drone_id in owner:
                continue  # 已被分配
            drone = problem.drones[drone_id]
            if not problem.is_core_member(drone):
                continue  # 非核心成员可以空闲
            source = problem.tasks.get(drone.current_task_id or "")
            # 源任务必须仍在活跃列表中且分配被允许
            if source not in tasks or not problem.assignment_allowed(drone, source):
                continue
            current = selected[source.task_id]
            if len(current) >= source.requirement.max_agents:
                continue  # 源任务已满
            # 检查同步窗口后恢复
            trial = current + [drone_id]
            if self._sync_window_feasible(problem, source, trial):
                current.append(drone_id)
                owner[drone_id] = source.task_id

        # ─── 步骤 6：修复人数不足的联盟 ───
        # 对每个人数 < 最低需求的任务，尝试从空闲或盈余任务中抽调无人机补充。
        for task in tasks:
            current = selected[task.task_id]
            needed = task.requirement.min_agents - len(current)
            if needed <= 0:
                continue  # 已满足最低需求
            # 构建候选列表：格式 (优先级等级, 代价, 无人机ID, 源任务ID或None)
            candidates: list[tuple[int, float, str, str | None]] = []
            for drone_id in free_drone_ids:
                if not self._assignment_allowed(problem, drone_id, task):
                    continue
                source_task_id = owner.get(drone_id)
                if source_task_id is None:
                    # 空闲无人机：最高优先级（等级 0）
                    candidates.append(
                        (
                            0,
                            problem.assignment_cost(
                                problem.drones[drone_id],
                                task,
                            ),
                            drone_id,
                            None,
                        )
                    )
                    continue
                source_task = problem.tasks[source_task_id]
                # 盈余任务中的无人机：源任务人数 > 最低需求 且 非驻留锁定
                # 等级 1（次于空闲无人机）
                if (
                    source_task_id != task.task_id
                    and len(selected[source_task_id])
                    > source_task.requirement.min_agents
                    and not problem.dwell_locked(problem.drones[drone_id])
                ):
                    candidates.append(
                        (
                            1,
                            problem.assignment_cost(
                                problem.drones[drone_id],
                                task,
                            ),
                            drone_id,
                            source_task_id,
                        )
                    )

            # 按优先级等级和代价排序，逐个尝试添加
            added: list[tuple[str, str | None]] = []
            planned_donations: dict[str, int] = {}  # 计划从各源任务抽调的数量
            for _, _, drone_id, source_task_id in sorted(candidates):
                if len(added) >= needed:
                    break  # 已凑够
                if source_task_id is not None:
                    source_task = problem.tasks[source_task_id]
                    # 检查抽调后源任务是否仍满足最低需求
                    remaining_after_donation = (
                        len(selected[source_task_id])
                        - planned_donations.get(source_task_id, 0)
                        - 1
                    )
                    if remaining_after_donation < source_task.requirement.min_agents:
                        continue  # 抽调后源任务人数不足，跳过
                # 检查同步窗口约束
                trial = current + [item[0] for item in added] + [drone_id]
                if self._sync_window_feasible(problem, task, trial):
                    added.append((drone_id, source_task_id))
                    if source_task_id is not None:
                        planned_donations[source_task_id] = (
                            planned_donations.get(source_task_id, 0) + 1
                        )
            # 若成功凑齐所需人数，执行抽调
            if len(added) == needed:
                for drone_id, source_task_id in added:
                    if source_task_id is not None:
                        selected[source_task_id].remove(drone_id)  # 从源任务移除
                    current.append(drone_id)                         # 加入目标任务
                    owner[drone_id] = task.task_id
            elif not any(
                # 若未凑齐且当前联盟中无必须保持的无人机 → 释放碎片
                problem.dwell_locked(problem.drones[drone_id])
                or problem.is_core_member(problem.drones[drone_id])
                for drone_id in current
            ):
                for drone_id in current:
                    owner.pop(drone_id, None)
                current.clear()

        # ─── 步骤 7：剪除对缩短完成时间无贡献的可选成员 ───
        self._prune_unhelpful_optional(problem, tasks, selected, owner)
        return selected

    @staticmethod
    def _prune_unhelpful_optional(
        problem: AllocationProblem,
        tasks: list[Task],
        selected: dict[str, list[str]],
        owner: dict[str, str],
    ) -> None:
        """剪除打击任务中对缩短完成时间无贡献的可选成员。

        对每个打击任务，若人数超过最低需求，逐个评估移除每个非核心成员
        对完成时间的影响。若移除后完成时间增加量 < 最小增益阈值，
        则认为该成员"无用"，将其移除。

        移除顺序：选择影响最小的先移除（loss 最小、代价最高的优先移除）。
        """
        for task in tasks:
            if task.mode.value != "strike":
                continue  # 仅对打击任务执行
            current = selected[task.task_id]
            # 当人数超过最低需求时，尝试移除
            while len(current) > task.requirement.min_agents:
                baseline = problem.estimated_completion_time(task, current)
                removable: list[tuple[float, float, str]] = []
                for drone_id in current:
                    drone = problem.drones[drone_id]
                    # 核心成员不可移除
                    if problem.is_core_member(drone):
                        continue
                    # 计算移除后的完成时间增加量
                    reduced = [item for item in current if item != drone_id]
                    loss = problem.estimated_completion_time(task, reduced) - baseline
                    # 若移除后完成时间增加量 < 最小增益阈值 → 该成员无用
                    if loss < problem.config.optional_min_completion_gain:
                        removable.append(
                            (
                                loss,                                   # 损失（越小越该移除）
                                -problem.assignment_cost(drone, task),   # 负代价（代价高的优先移除）
                                drone_id,
                            )
                        )
                if not removable:
                    break  # 没有可移除的成员，停止
                # 选择损失最小、代价最高的成员移除
                _, _, drone_id = min(removable)
                current.remove(drone_id)
                owner.pop(drone_id, None)

    @staticmethod
    def _locked_assignments(
        problem: AllocationProblem,
        tasks: list[Task],
    ) -> tuple[dict[str, list[str]], list[str]]:
        """确定锁定分配和空闲无人机列表。

        锁定分配：对"必须保持当前分配"的无人机（驻留锁定或不可抢占的核心成员），
        将其锁定在当前任务中，不参与 PSO 搜索。

        Returns:
            (selected, free_drone_ids) 元组：
            - selected: 任务 ID → 已锁定的无人机列表；
            - free_drone_ids: 参与搜索的空闲无人机 ID 列表。
        """
        selected = {task.task_id: [] for task in tasks}
        task_by_id = {task.task_id: task for task in tasks}
        free_drone_ids: list[str] = []
        for drone in sorted(problem.drones.values(), key=lambda item: item.drone_id):
            if not drone.available:
                continue  # 不可用的无人机跳过
            task = task_by_id.get(drone.current_task_id or "")
            if (
                task is not None
                and problem.must_hold_current(drone)                  # 必须保持当前分配
                and problem.assignment_allowed(drone, task)            # 分配仍然合法
                and len(selected[task.task_id]) < task.requirement.max_agents  # 未超上限
            ):
                selected[task.task_id].append(drone.drone_id)
            else:
                free_drone_ids.append(drone.drone_id)  # 加入搜索空间
        return selected, free_drone_ids

    @staticmethod
    def _assignment_allowed(
        problem: AllocationProblem,
        drone_id: str,
        target_task: Task,
    ) -> bool:
        """代理方法：检查无人机是否允许分配到目标任务。

        直接委托给 ``AllocationProblem.assignment_allowed``，
        存在是为了在解码修复流程中提供统一接口。
        """
        drone = problem.drones[drone_id]
        return problem.assignment_allowed(drone, target_task)

    @staticmethod
    def _sync_window_feasible(
        problem: AllocationProblem,
        task: Task,
        drone_ids: list[str],
    ) -> bool:
        """检查联盟是否满足同步窗口约束。

        若任务设置了同步窗口，要求所有成员的 ETA 最大差值 ≤ 窗口值。
        无窗口设置或人数 < 2 时自动通过。
        """
        window = task.requirement.synchronization_window
        if window is None or len(drone_ids) < 2:
            return True
        arrival_times = [
            problem.eta(problem.drones[drone_id], task)
            for drone_id in drone_ids
        ]
        return max(arrival_times) - min(arrival_times) <= window

    @staticmethod
    def _make_plan(
        problem: AllocationProblem,
        selected: dict[str, list[str]],
        started: float,
    ) -> AllocationPlan:
        """构建最终的分配方案对象。

        Parameters:
            problem: 分配问题抽象。
            selected: 最终的"任务→无人机列表"映射。
            started: 求解开始时间戳（用于计算求解耗时）。

        Returns:
            包含分配结果、未满足任务、目标函数值和求解时间的分配方案。
        """
        return AllocationPlan(
            timestamp=problem.now,
            reason=problem.reason,
            assignments=build_assignments(problem, selected),
            unmet_tasks=unmet_tasks(problem, selected),
            objective=objective_for(problem, selected),
            solve_time_seconds=perf_counter() - started,
        )
