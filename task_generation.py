# -*- coding: utf-8 -*-
"""
任务生成模块（task_generation.py）
==================================

本模块在整个任务分配系统中的角色：
    "任务分配"流程的第二步 —— **将意图识别模块的输出（敌方意图概率分布）
    转化为可执行的任务（Task），并决定每个任务的响应模式、优先级和截止时间。**

与意图识别模块的关系（流水线架构）：
    intent_recognition.py  →  输出 {STRIKE: 0.7, RECON: 0.2, ...}
           ↓
    task_generation.py     →  决定 ResponseMode，创建 Task，计算 priority
           ↓
    分配引擎（engine.py）  →  将 Task 分配给具体的无人机执行

核心问题：从"意图"到"响应模式"的映射逻辑是什么？
    如果敌方意图是"打击"，我们应该拦截（STRIKE）。
    如果敌方意图是"侦察"，我们应该跟踪监视（TRACK），而非浪费火力去摧毁。
    如果敌方意图是"诱饵"，我们应该跟踪（TRACK），不要上当去追击。
    如果敌方意图是"阻滞"，我们应该抓捕/驱离（CAPTURE）。

安全机制：
    1. 紧急覆盖：敌方已进入核心区不可接受的逼近距离 → 强制 STRIKE
    2. 预警区锁定：敌方进入预警区且模式为 STRIKE → 保持 STRIKE 不降级
    3. 低置信度默认：意图识别不清晰时 → 默认 TRACK（保守策略）
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
from math import isfinite

from .config import AllocationConfig
from .models import (
    EnemyGroup,
    Intent,
    ResponseMode,
    Task,
    TaskStatus,
)


# ---------------------------------------------------------------------------
# 意图 → 响应模式映射表
# ---------------------------------------------------------------------------

INTENT_TO_MODE: dict[Intent, ResponseMode] = {
    # 打击意图 → 打击响应
    # 敌方冲核心区而来，必须以最高优先级的火力拦截
    Intent.STRIKE: ResponseMode.STRIKE,

    # 侦察意图 → 跟踪响应（而非打击）
    # 设计理由：侦察机不直接构成物理摧毁威胁。如果用打击模式应对，
    # 会浪费昂贵的拦截弹/无人机在"无害"目标上，同时暴露我方火力部署。
    # 正确的做法是跟踪监视，获取其侦察目标的情报，必要时可以后续打击。
    Intent.RECONNAISSANCE: ResponseMode.TRACK,

    # 诱饵意图 → 跟踪响应（而非打击）
    # 设计理由：诱饵的战术目的是吸引火力、暴露防线、消耗弹药。
    # 如果用打击模式应对，正中对方下怀 —— 你打了诱饵，真正的打击机群趁虚而入。
    # 因此对诱饵只需要跟踪，确认它不是真正威胁即可。
    Intent.DECOY: ResponseMode.TRACK,

    # 阻滞意图 → 抓捕/驱离响应
    # 设计理由：阻滞编队不一定要摧毁，它们只是在关键航道上"堵路"。
    # 抓捕（CAPTURE）意味着派出无人机对其实施驱离、压制或捕获，
    # 确保航道畅通即可，不需要摧毁全部阻滞单位。
    Intent.BLOCKING: ResponseMode.CAPTURE,
}


# ---------------------------------------------------------------------------
# 任务生成器
# ---------------------------------------------------------------------------

class TaskGenerator:
    """
    任务生成器 —— 为每个敌方编队创建并维护一个活动任务。

    设计原则：
        每个敌方编队在任何时刻**最多只有一个活动任务**。
        如果编队的意图发生变化（例如从侦察变为打击），旧任务会被取消，
        新任务会被创建。这确保了无人机编队始终执行与当前态势匹配的任务。
    """

    def __init__(self, config: AllocationConfig) -> None:
        """
        初始化任务生成器。

        参数：
            config: 全局分配配置，包含紧急时间阈值、置信度阈值、
                    编队模板、半径参数等
        """
        self.config = config

        # 每个编队的任务代际计数器
        # 用途：当同一编队的任务因模式变化而重新生成时，
        # 代际号递增，保证 task_id 唯一且能区分"第几代任务"
        # 例如 group_1:strike:1 → group_1:strike:2 → group_1:track:3
        self._generation_by_group: defaultdict[str, int] = defaultdict(int)

        # 预警区打击锁定集合
        # 用途：记录哪些编队曾经在预警区内触发了打击响应。
        # 一旦进入此集合，只要编队还在预警区内，模式就锁定为 STRIKE，
        # 不会因意图推断的变化而降级为其他模式。
        # 设计理由：安全策略——宁可误判打击，不可漏判打击。
        #   "假阳性"（把侦察当打击）浪费弹药；
        #   "假阴性"（把打击当侦察）可能丢失要地。
        #   在靠近核心区的预警区内，容错率必须偏向安全侧。
        self._warning_zone_strike_latches: set[str] = set()

    # ------------------------------------------------------------------
    # 模式选择
    # ------------------------------------------------------------------

    def select_mode(self, group: EnemyGroup) -> tuple[ResponseMode, str]:
        """
        为给定敌方编队选择响应模式。

        决策优先级（从上到下依次检查）：
            优先级 1（最高）：紧急覆盖
                如果编队到达核心区的时间低于紧急阈值 →
                无论意图推断结果如何，直接选择 STRIKE。
                这是最后的安全防线。

            优先级 2：置信度检查
                如果意图识别的主导意图置信度低于阈值 →
                默认选择 TRACK（保守策略）。
                设计理由：意图不清晰时，不应冒然决策。TRACK 是
                信息收集行为，不给敌方反馈任何有价值的信息。

            优先级 3：意图映射
                置信度足够时，直接按 INTENT_TO_MODE 表映射。

        返回：
            (响应模式, 选择原因) 元组。
            原因字符串用于日志和调试，例如 "emergency_override" 或
            "intent:strike" 或 "low_intent_confidence"。
        """
        # ---- 优先级 1：紧急覆盖 ----
        # 计算编队以当前速度飞行到达核心区边界所需的时间
        time_to_core = group.time_to_radius(
            self.config.protected_center,
            self.config.protected_radius,
        )
        # 如果时间低于紧急阈值（例如 8 秒），强制切换到打击模式
        # 设计理由：时间窗口已经短到来不及思考和犹豫，
        # 唯一正确的决定就是立刻拦截。
        if time_to_core <= self.config.emergency_time_to_protected_area:
            return ResponseMode.STRIKE, "emergency_override"

        # ---- 优先级 2：置信度检查 ----
        # 获取意图识别模块输出的主导意图和置信度
        intent, confidence = group.dominant_intent()
        # 如果置信度低于阈值（例如 0.4），说明意图推断不够可靠
        if confidence < self.config.intent_confidence_threshold:
            # 退回保守策略：跟踪监视，收集更多信息
            return ResponseMode.TRACK, "low_intent_confidence"

        # ---- 优先级 3：意图映射 ----
        # 置信度足够，直接映射
        return INTENT_TO_MODE[intent], f"intent:{intent.value}"

    # ------------------------------------------------------------------
    # 优先级计算
    # ------------------------------------------------------------------

    def priority_for(self, group: EnemyGroup, mode: ResponseMode) -> float:
        """
        计算任务的优先级数值。

        优先级公式：
            priority = mode_bonus
                     + 100.0 × threat_level
                     + 8.0 × group_size
                     + 180.0 × urgency

        各项解析：

            (1) mode_bonus（模式基准分）：
                STRIKE  = 120   —— 最高，因为防御性拦截的紧迫性无可替代
                CAPTURE = 65    —— 中等，抓捕/驱离重要但不如直接拦截紧急
                TRACK   = 20    —— 最低，跟踪监视是信息行为，可以排队等待

                设计理由：这三个值之间有明确的"阶跃"差距。
                120-65=55 >> 8（单机规模分），所以模式本身决定了优先级的大格局，
                其他因素只是在同模式内部做微调。

            (2) 100.0 × threat_level（威胁等级加权）：
                threat_level ∈ [0, 1]，由敌方编队的多个因素综合评估。
                威胁等级每增加 0.1，优先级增加 10。
                所以最高威胁和最低威胁之间有 100 分的差 ——
                足以超越单个模式级别的差异（例如高威胁的 TRACK
                可能优先于低威胁的 CAPTURE）。

            (3) 8.0 × group_size（编队规模加权）：
                每多一架敌机，优先级增加 8。
                这个系数相对较小，因为编队规模对任务紧急度的影响
                不如模式选择和威胁等级大。
                4 架编队 vs 1 架编队的差距只有 24 分（不到半个模式等级）。

            (4) 180.0 × urgency（紧迫度加权）：
                urgency = 1 / (1 + time_to_core / 30)
                这是一个双曲衰减函数：
                - time_to_core = 0s   → urgency = 1.0  → 加 180 分
                - time_to_core = 30s  → urgency = 0.5  → 加 90 分
                - time_to_core = 60s  → urgency = 0.33 → 加 60 分
                - time_to_core = ∞    → urgency = 0.0  → 加 0 分

                180 是所有系数中最大的，设计意图是：
                当一个编队即将突入核心区时，紧迫度应压倒一切。
                180 + 120(STRIKE) = 300，即使是没有威胁的小编队，
                只要马上要突破，优先级也会飙升。
        """
        # 计算到核心区的时间（与 select_mode 中的逻辑相同）
        time_to_core = group.time_to_radius(
            self.config.protected_center,
            self.config.protected_radius,
        )

        # 紧迫度 = 双曲衰减函数
        # 如果 time_to_core 是无穷大（目标在远离），urg = 0
        urgency = 0.0 if not isfinite(time_to_core) else 1.0 / (1.0 + time_to_core / 30.0)

        # 模式基准分
        mode_bonus = {
            ResponseMode.STRIKE: 120.0,
            ResponseMode.CAPTURE: 65.0,
            ResponseMode.TRACK: 20.0,
        }[mode]

        # 四项加权求和
        return (
            mode_bonus
            # 威胁等级：clamp 到 [0, 1] 防止异常值
            + 100.0 * max(0.0, min(1.0, group.threat_level))
            # 编队规模：至少 1 架，防止空编队导致零分
            + 8.0 * max(1, group.size)
            # 紧迫度：权重最大，确保紧急目标不会被低优先级的任务插队
            + 180.0 * urgency
        )

    # ------------------------------------------------------------------
    # 截止时间计算
    # ------------------------------------------------------------------

    def deadline_for(self, group: EnemyGroup, now: float) -> float:
        """
        计算任务的截止时间（绝对时间戳）。

        逻辑：
            - 如果敌方到核心区的时间是有限的（正在逼近）：
              deadline = 当前时间 + max(1.0, time_to_core)
              即最晚在敌方到达核心区之前必须完成分配和拦截。
              max(1.0, ...) 防止 time_to_core 为 0 或极小时
              deadline 等于当前时间（任务刚创建就过期）。

            - 如果敌方在远离（time_to_core 无穷大）：
              deadline = 当前时间 + 默认任务时间窗口
              例如 180 秒后过期，届时需要重新评估。

        为什么 deadline 很重要？
            分配引擎使用 deadline 来判断任务是否"逾期"。
            逾期的任务优先级会被降低或任务被取消，
            防止资源僵死在已经不可能完成的任务上。
        """
        time_to_core = group.time_to_radius(
            self.config.protected_center,
            self.config.protected_radius,
        )
        if isfinite(time_to_core):
            return now + max(1.0, time_to_core)
        # 远离中的目标使用默认时间窗口
        return now + self.config.default_task_horizon

    # ------------------------------------------------------------------
    # 任务需求（兵力需求）
    # ------------------------------------------------------------------

    def requirement_for(
        self,
        group: EnemyGroup,
        mode: ResponseMode,
    ):
        """
        计算执行此任务所需的无人机兵力需求。

        参数：
            group: 敌方编队
            mode:  响应模式

        逻辑：
            - 非 STRIKE 模式：直接返回配置文件中的编队模板。
              例如 TRACK 模式固定需要 1 架无人机跟踪，CAPTURE 需要 2 架。

            - STRIKE 模式（特殊处理）：
              打击任务需要根据敌方编队规模动态决定需要多少架无人机。
              minimum_agents = max(1, 敌方数量)
              maximum_agents = minimum_agents + 额外冗余

              为什么最少要等于敌方数量？
                至少需要 1 对 1 才能保证拦截覆盖。
                如果敌方 3 架、我方只派 1 架，其他 2 架可以绕过去。

              为什么 maximum 要加冗余？
                冗余（strike_max_extra_agents）提供安全余量。
                例如敌方 3 架 → 至少 3 架，最多 5 架。
                多出的 2 架可以作为备份（如果主力无人机被击落）。

              roles 字段为每架参与打击的无人机分配独立角色，
              格式为 "strike_slot_1_of_5"、"strike_slot_2_of_5" 等。
              后续控制器根据角色编号计算每架无人机的拦截角度。
        """
        # 获取该模式的编队模板（包含默认 min/max_agents 和 roles）
        template = self.config.formations[mode]

        if mode == ResponseMode.TRACK:
            return template

        if mode == ResponseMode.STRIKE:
            # 最少需要与敌方数量相等的无人机
            minimum_agents = max(1, group.size)
            # 最多再多派出几架作为冗余/备份
            maximum_agents = minimum_agents + self.config.strike_max_extra_agents
        elif mode == ResponseMode.CAPTURE:
            minimum_agents = template.min_agents
            maximum_agents = template.max_agents
        else:
            return template

        # 为每架参与作战的无人机生成均匀分布槽位角色
        # 角色格式：{mode}_slot_1_of_N, {mode}_slot_2_of_N, ...
        # 例如：capture_slot_1_of_4, capture_slot_2_of_4, ...
        # 这个编号在控制器中用于计算每架无人机的切入/围堵角度
        roles = tuple(
            f"{mode.value}_slot_{index + 1}_of_{maximum_agents}"
            for index in range(maximum_agents)
        )

        # 用计算出的参数替换模板中的默认值
        return replace(
            template,
            min_agents=minimum_agents,
            max_agents=maximum_agents,
            roles=roles,
        )

    # ------------------------------------------------------------------
    # 任务同步（主入口）
    # ------------------------------------------------------------------

    def synchronize(
        self,
        groups: dict[str, EnemyGroup],
        tasks: dict[str, Task],
        now: float,
        mode_overrides: Mapping[str, tuple[ResponseMode, str]] | None = None,
    ) -> list[str]:
        """
        同步任务列表与当前态势 —— 这是任务生成器的主入口方法。

        每帧调用一次，执行以下逻辑：
            1. 清理：取消那些对应敌方编队已消失/已消灭的任务
            2. 评估：为每个活跃编队重新选择响应模式
            3. 锁存：应用预警区打击锁定逻辑
            4. 更新或重建：如果模式没变 → 更新参数；模式变了 → 取消旧任务+建新任务
            5. 返回变化列表：让上层知道哪些任务需要触发重新分配

        参数：
            groups:         当前所有敌方编队 {group_id: EnemyGroup}
            tasks:          当前所有任务 {task_id: Task}（原地修改）
            now:            当前仿真时间
            mode_overrides: 可选的模式覆盖（由外部干预注入）

        返回：
            状态发生变化的任务 ID 列表（新增、取消、模式变更）。
        """
        changed: list[str] = []

        # ---- 建立"编队 → 活动任务"的快速查找表 ----
        active_by_group = {
            task.group_id: task
            for task in tasks.values()
            if task.is_active
        }

        # ---- 步骤 1：确定哪些编队仍然"需要关注" ----
        # 过滤条件：编队存在、活跃、未被消灭、未被控制
        valid_group_ids = {
            group_id
            for group_id, group in groups.items()
            if group.active and not group.neutralized and not group.controlled
        }

        # ---- 步骤 2：清理失效编队的任务 ----
        # 如果某个活动任务对应的编队已经不存在或失效了
        for group_id, task in active_by_group.items():
            if group_id not in valid_group_ids:
                # 取消任务而不是删除 —— 保留历史记录
                task.status = TaskStatus.CANCELLED
                task.completed_at = now
                task.terminal_reason = "group_inactive"
                changed.append(task.task_id)

        # ---- 步骤 3 & 4：为每个活跃编队处理任务 ----
        for group_id in sorted(valid_group_ids):
            # sorted() 确保处理顺序稳定，方便调试/回放
            group = groups[group_id]

            # 检查是否有外部覆盖（用于测试或人工干预场景）
            override = (mode_overrides or {}).get(group_id)
            mode, reason = override if override is not None else self.select_mode(group)

            existing = active_by_group.get(group_id)

            # ---- 预警区打击锁定逻辑 ----
            # 核心思想：如果敌方已经进入预警区，且当前模式为打击，
            # 或曾经在本轮预警区内触发过打击，就锁定为打击模式，不允许降级。
            # 这样可以避免"敌方逼近 → 打击 → 敌方减速 → 意图变侦察 →
            # 取消打击 → 敌方又加速 → 来不及重新拦截"的危险情况。
            inside_warning = (
                group.distance_to(self.config.protected_center)
                <= self.config.warning_radius
            )
            if inside_warning and (
                # 条件 a: 当前选择的模式本来就是打击
                mode == ResponseMode.STRIKE
                # 条件 b: 这个编队之前已经在预警区内被锁定了打击
                or group_id in self._warning_zone_strike_latches
                # 条件 c: 这个编队当前有一个活动任务且模式是打击
                #         （即使意图推断变了，保留正在执行的打击任务）
                or (
                    existing is not None
                    and existing.mode == ResponseMode.STRIKE
                )
            ):
                # 加入锁定集合，强制使用打击模式
                self._warning_zone_strike_latches.add(group_id)
                mode = ResponseMode.STRIKE
                # 如果原选择不是打击（被锁定了），记录原因
                if override is None:
                    reason = "warning_zone_strike_latched"
            elif not inside_warning:
                # 编队离开预警区后，解除锁定
                # 下次再进入时根据实际情况重新评估
                self._warning_zone_strike_latches.discard(group_id)

            # ---- 模式未变：只需更新参数 ----
            if (
                existing is not None
                and existing.is_active
                and existing.mode == mode
            ):
                # 更新优先级（随时间/距离变化）
                existing.priority = self.priority_for(group, mode)
                # 更新截止时间
                existing.deadline = self.deadline_for(group, now)
                # 更新兵力需求（编队规模可能变化）
                existing.requirement = self.requirement_for(group, mode)
                # 不需要触发重新分配，继续下一个编队
                continue

            # ---- 模式变化：取消旧任务 ----
            if existing is not None and existing.is_active:
                existing.status = TaskStatus.CANCELLED
                existing.completed_at = now
                existing.terminal_reason = f"mode_changed_to:{mode.value}"
                changed.append(existing.task_id)

            # ---- 创建新任务 ----
            # 代际计数器递增
            self._generation_by_group[group_id] += 1
            generation = self._generation_by_group[group_id]

            # 生成唯一任务 ID
            # 格式：{编队ID}:{模式}:{代际}
            # 例如 "group_a:strike:3" 表示 group_a 的第 3 代打击任务
            task_id = f"{group_id}:{mode.value}:{generation}"

            # 创建 Task 对象并加入任务字典
            task = Task(
                task_id=task_id,
                group_id=group_id,
                mode=mode,
                priority=self.priority_for(group, mode),
                deadline=self.deadline_for(group, now),
                requirement=self.requirement_for(group, mode),
                created_at=now,
                generation_reason=reason,
            )
            tasks[task_id] = task

            # 记录此任务需要触发分配
            changed.append(task_id)

        return changed
