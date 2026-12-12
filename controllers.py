# -*- coding: utf-8 -*-
"""
运动控制器模块（controllers.py）
================================

本模块在整个任务分配系统中的角色：
    "任务分配"流程的第三步 —— **将分配引擎的决策（哪个无人机执行哪个任务、
    扮演什么角色）转化为每架无人机的具体运动指令（目标位置和目标速度），
    并逐帧更新无人机在仿真环境中的位置和速度。**

与前面模块的关系：
    intent_recognition.py  →  推断敌方意图
    task_generation.py     →  生成响应任务
    engine.py (分配引擎)    →  将任务配给无人机，指定角色
    controllers.py         →  根据任务模式+角色计算每架无人机飞向哪里

为什么需要独立的控制器模块？
    决策（"应该拦截 group_a"）和执行（"无人机具体飞到哪个坐标"）是两个层面。
    控制器的职责是**运动学层面的实现**，它不关心"为什么要拦截"，
    只关心"如何高效地完成拦截"。这种分层设计让：
    - 分配引擎可以专注在高层次策略决策
    - 控制器可以专注在低层次运动执行
    - 两者可以独立优化和替换

核心算法：
    1. 比例导引（Proportional Navigation）：追击拦截的基础
    2. 穿越点拦截：在目标进入关键区域前设置"伏击点"
    3. 前馈+反馈控制：结合目标运动预测和位置误差修正
"""

from __future__ import annotations

from math import cos, pi, sin, sqrt

from .engine import DynamicAllocationEngine
from .geometry import add, limit, normalize, scale, subtract
from .models import DroneState, ResponseMode, Vector2


# ---------------------------------------------------------------------------
# 角色角度映射表
# ---------------------------------------------------------------------------

ROLE_ANGLES = {
    # -------- 拦截角色 --------
    # 左侧拦截：从目标行进方向的左侧 90° 切入
    "intercept_left": pi / 2,       # +90°
    # 右侧拦截：从目标行进方向的右侧 90° 切入
    "intercept_right": -pi / 2,     # -90°
    # 后方拦截：从目标后方 180° 追击
    "intercept_rear": pi,           # 180°

    # -------- 观察角色（跟踪/侦察响应）--------
    # 主观察位：偏移 +2.5 弧度（约 143°），在目标侧后方观察
    "observer_primary": 2.5,
    # 副观察位：偏移 -2.5 弧度（约 -143°），与主观察位对称
    "observer_secondary": -2.5,

    # -------- 围堵角色（抓捕/阻滞响应）--------
    # 北、东、南、西四方围堵，覆盖目标的四个方向出口
    "contain_north": pi / 2,        # 上方（90°）
    "contain_east": 0.0,            # 右方（0°）
    "contain_south": -pi / 2,       # 下方（-90°）
    "contain_west": pi,             # 左方（180°）
}


# ---------------------------------------------------------------------------
# 角色 → 角度 转换函数
# ---------------------------------------------------------------------------

def role_angle(role: str) -> float:
    """
    将角色字符串转换为包围角度（弧度）。

    三种角色格式：
        1. 预定义角色（如 "intercept_left"、"contain_north"）：
           直接查 ROLE_ANGLES 表，找不到则返回 0（默认正前方）。

        2. 动态打击槽位（如 "strike_slot_3_of_5"）：
           按均匀圆周分布解析角度，用于打击编队的多方向切入。

        3. 动态围捕槽位（如 "contain_slot_2_of_4"）：
           同样按均匀圆周分布解析角度，用于四面包围时的动态槽位。
    """
    if role.startswith("strike_slot_") or role.startswith("contain_slot_"):
        try:
            slot_text, count_text = role.split("_of_")
            slot = int(slot_text.split("_")[-1]) - 1
            count = int(count_text)
            if count > 0:
                return 2.0 * pi * slot / count
        except (TypeError, ValueError):
            pass

    return ROLE_ANGLES.get(role, 0.0)


# ---------------------------------------------------------------------------
# 简单任务控制器
# ---------------------------------------------------------------------------

class SimpleTaskController:
    """
    运动学控制器 —— 仅用于执行分配决策，不做自主决策。

    设计理念：
        控制器是"纯执行者"，输入是"目标位置+目标速度"，
        输出是"加速度指令"（通过速度更新间接实现）。
        它不判断哪个目标更重要、不需要拦截 ——
        这些决策都在上游（意图识别 → 任务生成 → 分配引擎）完成。

    控制架构（两层）：
        1. 外层（target_for）：根据任务模式和角色计算期望位置
        2. 内层（step）：根据期望位置和目标运动计算速度/加速度指令

    物理约束：
        - max_speed：无人机最大飞行速度（m/s）
        - max_acceleration：无人机最大加速度（m/s²）
        - 这些约束在 step() 中通过 limit() 函数强制执行
    """

    def __init__(
        self,
        max_speed: float = 42.0,
        max_acceleration: float = 18.0,
        capture_radius: float = 85.0,
        tracking_radius: float = 115.0,
        strike_effect_radius: float = 65.0,
        strike_intercept_radius: float = 900.0,
        protected_center: Vector2 = (0.0, 0.0),
        station_count: int = 8,
    ) -> None:
        """
        初始化运动控制器。

        参数说明：
            max_speed:               无人机最大速度 (42 m/s ≈ 151 km/h)
            max_acceleration:        无人机最大加速度 (18 m/s² ≈ 1.84g)
            capture_radius:          抓捕/围堵模式的盘旋半径
            tracking_radius:         跟踪监视模式的盘旋半径
            strike_effect_radius:    打击生效半径 —— 无人机进入此范围内视为"已接敌"
            strike_intercept_radius: 打击拦截半径 —— 目标进入此范围内触发拦截计算
            protected_center:        保护区域中心坐标
            station_count:           空闲无人机待命点数量（均匀分布在这个数目的位置上）
        """
        self.max_speed = max_speed
        self.max_acceleration = max_acceleration
        # 抓捕围堵的盘旋半径（比跟踪更近，因为需要物理接触/压制）
        self.capture_radius = capture_radius
        # 跟踪监视的盘旋半径（比抓捕更远，保持安全距离观察）
        self.tracking_radius = tracking_radius
        # 打击生效半径：无人机距离目标小于此距离时，打击判定生效
        self.strike_effect_radius = strike_effect_radius
        # 打击拦截半径：目标距离保护中心小于此距离时，触发拦截计算
        self.strike_intercept_radius = strike_intercept_radius
        # 保护区域中心
        self.protected_center = protected_center
        # 待命点数量（至少 1 个）
        if station_count <= 0:
            raise ValueError("station_count must be positive")
        self.station_count = station_count

    # ------------------------------------------------------------------
    # 仿真步进（逐帧更新所有无人机）
    # ------------------------------------------------------------------

    def step(self, engine: DynamicAllocationEngine, dt: float, now: float | None = None) -> None:
        """
        执行一个仿真时间步（dt 秒），更新所有无人机的位置和速度。

        这是控制器的核心入口，每帧调用一次。

        运动学更新流程（每架无人机）：
            1. 计算目标点 → target_for()
            2. 计算位置误差 = target - position
            3. 计算接近速度（闭环控制） = 归一化误差 × min(最大速度, 有效速度, 0.75×距离)
            4. 计算目标速度前馈 = _target_velocity() （预测敌方运动）
            5. 合成期望速度 = limit(接近速度 + 前馈速度, 最大速度)
            6. 计算加速度 = limit(期望速度 - 当前速度, 最大加速度×dt)
            7. 更新速度 = limit(当前速度 + 加速度, 最大速度)
            8. 更新位置 = 当前位置 + 速度 × dt

        为什么需要前馈+反馈两种控制？
            - 纯反馈（只看位置误差）：无人机始终"追着目标的尾巴跑"，
              永远滞后。这在目标高速运动时效率极低。
            - 加入前馈（预测目标速度）：无人机可以"提前量"飞行，
              与目标在未来的某一点汇合，而不是一直跟在后面。
            - 本质上这是"比例导引"（Proportional Navigation）的离散实现。

        0.75 系数的含义：
            closing_velocity 中 0.75 × 距离 这一项是为了防止无人机在
            接近目标时速度过大导致 overshoot（冲过头）。
            当距离很远时此项很大（不限制速度），当距离近时此项变小（减速接近）。
            这是一个简单的"软着陆"（soft landing）策略。
        """
        for drone in engine.drones.values():
            # ---- 步骤 1：计算目标位置 ----
            target = self.target_for(drone, engine, now)

            # ---- 步骤 2：位置误差 ----
            error = subtract(target, drone.position)

            # ---- 步骤 3：接近速度（反馈分量） ----
            # 使用 min 限制接近速度的三个上界：
            #   1. max_speed：物理极限
            #   2. effective_speed：考虑了燃油/损伤的实际可用速度
            #   3. 0.75 × 距离：距离越近速度越慢（防 overshoot）
            closing_velocity = scale(
                normalize(error),
                min(
                    self.max_speed,
                    drone.effective_speed,
                    0.75 * max(0.0, (error[0] ** 2 + error[1] ** 2) ** 0.5),
                ),
            )

            # ---- 步骤 4：目标速度前馈（前馈分量） ----
            # 预测目标下一时刻的位置，让无人机"飞向未来"
            feedforward = self._target_velocity(drone, engine, now)

            # ---- 步骤 5：合成期望速度 ----
            # 反馈 + 前馈 = 最终期望速度，用 max_speed 做硬限制
            desired_velocity = limit(
                add(closing_velocity, feedforward),
                min(self.max_speed, drone.effective_speed),
            )

            # ---- 步骤 6：加速度 = 期望速度变化量 ----
            # limit 限制加速度不超过物理极限
            # 乘以 dt 是因为加速度是"单位时间"的速度变化量
            acceleration = limit(
                subtract(desired_velocity, drone.velocity),
                self.max_acceleration * dt,
            )

            # ---- 步骤 7：更新速度 ----
            drone.velocity = limit(
                add(drone.velocity, acceleration),
                min(self.max_speed, drone.effective_speed),
            )

            # ---- 步骤 8：更新位置（欧拉积分） ----
            drone.position = add(drone.position, scale(drone.velocity, dt))

    # ------------------------------------------------------------------
    # 目标速度前馈
    # ------------------------------------------------------------------

    def _target_velocity(
        self,
        drone: DroneState,
        engine: DynamicAllocationEngine,
        now: float | None = None,
    ) -> Vector2:
        """
        计算目标速度前馈 —— 目标（敌方编队自身）的运动速度。

        逻辑：
            - 如果没有任务 → 前馈速度为 0（飞到待命点不需要前馈）
            - 如果找不到任务对象 → 前馈速度为 0
            - 如果模式是 STRIKE → 使用 _strike_target_and_velocity
              返回的速度（打击情况下，穿越点拦截时前馈为 0，
              追击拦截时前馈为目标速度）
            - 其他模式 → 前馈速度 = 敌方编队的速度

        为什么跟踪/抓捕模式的前馈就是目标速度？
            因为这些模式下无人机需要与目标保持相对静止的编队关系
            （例如在目标周围 115m 处绕圈飞）。如果不加前馈，
            目标移动时无人机会被甩在后面，永远追不上偏移后的盘旋位置。
            加上前馈后，控制器保持的是"相对位置"而不是"绝对位置"。
        """
        if drone.current_task_id is None:
            return (0.0, 0.0)
        task = engine.tasks.get(drone.current_task_id)
        if task is None:
            return (0.0, 0.0)
        group = engine.groups.get(task.group_id)
        # 打击模式有特殊的截击前馈逻辑
        if group is not None and task.mode == ResponseMode.STRIKE:
            _, velocity = self._strike_target_and_velocity(drone, group, task, now)
            return velocity
        # 其他模式直接用目标速度作为前馈
        return group.velocity if group is not None else (0.0, 0.0)

    # ------------------------------------------------------------------
    # 目标点计算（根据任务模式和角色）
    # ------------------------------------------------------------------

    def target_for(
        self,
        drone: DroneState,
        engine: DynamicAllocationEngine,
        now: float | None = None,
    ) -> Vector2:
        """
        根据任务模式和无人机的角色，计算当前帧的目标位置。

        决策分支：
            1. 没有任务 → 返回待命点（idle station）
            2. 任务对象已消失 → 保持在当前位置
            3. STRIKE 模式 → 使用专门的两阶段拦截算法
            4. TRACK 模式 → 围绕目标盘旋，使用任务构型或默认跟踪半径
            5. CAPTURE 模式 → 围绕目标盘旋，使用任务构型或默认围捕半径

        角色角度（role_angle）的作用：
            在多机协作场景中，每架无人机有不同的角色角度。
            例如 4 架无人机跟踪同一目标，它们分别位于目标的
            0°、90°、180°、270° 方向，形成全方位覆盖。
            这个角度决定了无人机在目标周围的具体位置。

        为什么 TRACK 的盘旋半径（115m）大于 CAPTURE（85m）？
            - TRACK 是观察监视，需要保持安全距离防止被发现或攻击
            - CAPTURE 是抓捕驱离，需要更近的距离才能有效实施
        """
        # ---- 无任务：返回待命点 ----
        if drone.current_task_id is None:
            return self._idle_station(drone.drone_id, engine.config.protected_center)

        # ---- 任务对象不存在：保持在当前位置（悬停） ----
        task = engine.tasks.get(drone.current_task_id)
        if task is None or task.group_id not in engine.groups:
            return drone.position

        group = engine.groups[task.group_id]
        angle = role_angle(drone.current_role or "")

        # ---- STRIKE 模式：使用两阶段拦截算法 ----
        if task.mode == ResponseMode.STRIKE:
            target, _ = self._strike_target_and_velocity(drone, group, task, now)
            return target

        # ---- TRACK 模式：围绕目标盘旋 ----
        if task.mode == ResponseMode.TRACK:
            offset_radius = self._task_radius(task, now, self.tracking_radius)
            offset = (
                offset_radius * cos(angle),
                offset_radius * sin(angle),
            )
            return add(group.position, offset)

        # ---- CAPTURE 模式：围绕目标盘旋（更近） ----
        offset_radius = self._task_radius(task, now, self.capture_radius)
        offset = (
            offset_radius * cos(angle),
            offset_radius * sin(angle),
        )
        return add(group.position, offset)

    def _task_radius(
        self,
        task,
        now: float | None,
        fallback_radius: float,
    ) -> float:
        """读取任务对应的构型半径（静态版本，直接返回 fallback_radius）。"""
        return fallback_radius

    def _strike_target_and_velocity(
        self,
        drone: DroneState,
        group,
        task,
        now: float | None = None,
    ) -> tuple[Vector2, Vector2]:
        """
        打击拦截的核心算法 —— 返回目标位置和目标速度前馈。

        两阶段策略：
            【阶段 1：接敌阶段（距离 > 0.9 × strike_effect_radius）】
            无人机尚未进入打击生效距离，需要在目标到达关键区域之前完成拦截。

            策略 A（优先）：穿越点拦截（Crossing Point Interception）
                计算目标进入"拦截圈"（strike_intercept_radius）的时间和位置。
                如果无人机能在此之前赶到，则直接飞向穿越点设伏。
                这是最高效的策略 —— 让无人机在目标必经之路上等待。

            策略 B（降级）：追击拦截（Pursuit Interception）
                如果穿越点拦截来不及（目标已经太近或太快），
                则使用比例导引直接计算与目标的预测汇合点，追击拦截。

            【阶段 2：接敌后阶段（距离 ≤ 0.9 × strike_effect_radius）】
            无人机已经足够近，进入精确引导阶段。
            目标点 = 目标当前位置 + 角色偏移（近距离精确攻击）。

        两种拦截策略的优劣分析：
            ┌──────────────┬─────────────────────┬─────────────────────┐
            │              │ 穿越点拦截           │ 追击拦截             │
            ├──────────────┼─────────────────────┼─────────────────────┤
            │ 原理         │ 预测目标进入关键区域 │ 实时计算与目标的     │
            │              │ 的位置，提前设伏     │ 未来汇合点           │
            ├──────────────┼─────────────────────┼─────────────────────┤
            │ 优点         │ 效率最高（直线飞行） │ 适用性最广           │
            │              │ 能量消耗最低         │ 不受地形/区域约束    │
            │              │ 拦截位置可控         │                      │
            ├──────────────┼─────────────────────┼─────────────────────┤
            │ 缺点         │ 依赖准确的预测       │ 可能"追尾巴"飞远路   │
            │              │ 只适用于"进圈"场景   │ 能量消耗较大          │
            ├──────────────┼─────────────────────┼─────────────────────┤
            │ 适用场景     │ 目标正在逼近保护区域 │ 目标距离近或已      │
            │              │ 且无人机有足够时间   │ 错失设伏窗口         │
            └──────────────┴─────────────────────┴─────────────────────┘

        返回元组：
            (target_position, feedforward_velocity)
            - target_position: 无人机应飞向的目标坐标
            - feedforward_velocity: 前馈速度（穿越点拦截为 (0,0)，追击拦截为目标速度）
        """
        # 获取角色的包围角度
        angle = role_angle(drone.current_role or "")
        offset_radius = min(22.0, 0.35 * self.strike_effect_radius)

        offset = (
            offset_radius * cos(angle),
            offset_radius * sin(angle),
        )

        # 计算无人机到目标的当前距离
        separation = (
            (drone.position[0] - group.position[0]) ** 2
            + (drone.position[1] - group.position[1]) ** 2
        ) ** 0.5

        # ---- 阶段 2：接敌后（已经足够近） ----
        # 0.9 的系数提供了一点"缓冲"——在完全接敌前就切换到精确引导
        if separation <= 0.9 * self.strike_effect_radius:
            # 直接飞到目标当前位置 + 角色偏移（精确制导）
            # 前馈速度 = 目标速度（保持相对运动关系）
            return add(group.position, offset), group.velocity

        # ---- 阶段 1：接敌阶段 ----

        # ---- 策略 A：穿越点拦截 ----
        # 计算目标进入拦截圈的时间
        # 拦截圈 = 以 protected_center 为圆心、strike_intercept_radius 为半径的圆
        # 含义："目标什么时候会进入这个圈？在那个位置设伏最理想"
        crossing_time = self._circle_entry_time(
            group.position,       # 目标当前位置
            group.velocity,       # 目标当前速度
            self.protected_center, # 保护中心（拦截圈的圆心）
            self.strike_intercept_radius, # 拦截圈半径
        )

        speed = min(self.max_speed, drone.effective_speed)

        if crossing_time is not None:
            # 穿越点 = 目标在 crossing_time 秒后的位置
            crossing_point = add(
                group.position,
                scale(group.velocity, crossing_time),
            )

            # 加上角色偏移（无人机不从正中心拦截，而是从侧面切入）
            staged_target = add(crossing_point, offset)

            # 无人机飞到穿越点所需的时间
            travel_distance = (
                (staged_target[0] - drone.position[0]) ** 2
                + (staged_target[1] - drone.position[1]) ** 2
            ) ** 0.5

            # 判断：无人机能否在目标到达穿越点之前赶到？
            # 如果能 → 采用穿越点拦截策略
            # max(speed, 1e-9) 防止除零错误
            if travel_distance / max(speed, 1e-9) <= crossing_time:
                # 穿越点拦截：前馈速度为 0
                # 因为目标是飞到"某个固定位置设伏"，不是追着目标跑
                return staged_target, (0.0, 0.0)

        # ---- 策略 B：追击拦截（降级策略） ----
        # 穿越点拦截来不及，使用比例导引直接计算汇合点

        # _intercept_time 基于比例导引原理：
        # 假设 pursuer 以恒定速度 pursuer_speed 飞行，
        # 目标以恒定速度 target_velocity 飞行，
        # 求解 pursuer 追上 target 的最短时间
        intercept_time = self._intercept_time(
            drone.position,      # pursuer 当前位置
            group.position,      # target 当前位置
            group.velocity,      # target 速度
            speed,               # pursuer 速度
        )

        # 预测目标在 intercept_time 秒后的位置
        predicted = add(group.position, scale(group.velocity, intercept_time))

        # 追击拦截：前馈速度 = 目标速度
        # 因为无人机在追击过程中需要补偿目标的持续运动
        return add(predicted, offset), group.velocity

    # ------------------------------------------------------------------
    # 穿越点时间计算（圆的入口点）
    # ------------------------------------------------------------------

    @staticmethod
    def _circle_entry_time(
        position: Vector2,
        velocity: Vector2,
        center: Vector2,
        radius: float,
    ) -> float | None:
        """
        计算一个以恒定速度运动的点"进入"某个圆所需的时间。

        数学原理：
            求解 |position + velocity × t - center|² = radius²
            展开得到一个关于 t 的一元二次方程：at² + bt + c = 0
            其中：a = |velocity|², b = 2·(relative·velocity), c = |relative|² - radius²

        参数：
            position: 点的当前位置
            velocity: 点的恒定速度矢量
            center:   圆心
            radius:   圆的半径

        返回：
            进入圆的最早时间（秒），如果永远不会进入或已经在圆内则返回 None。

        特殊情况处理：
            - 已经在圆内（c ≤ 0）：返回 None（无需计算入口，已经在里面了）
            - 速度为 0（a ≈ 0）：返回 None（静止点永远进不了圈）
            - 无实数解（discriminant < 0）：返回 None（方向不对，不会进入）
        """
        # 相对位置 = 点位置 - 圆心
        relative = subtract(position, center)

        # 二次项系数 a
        # 如果已经在圆内（c ≤ 0）→ 已经在拦截区域内，返回 None
        c = relative[0] ** 2 + relative[1] ** 2 - radius**2
        if c <= 0.0:
            return None

        # a = |velocity|²（速度大小的平方）
        a = velocity[0] ** 2 + velocity[1] ** 2
        # b = 2 × (relative · velocity)
        # 点积的正负决定相对位置与速度是同向还是反向
        b = 2.0 * (
            relative[0] * velocity[0]
            + relative[1] * velocity[1]
        )

        # 速度为 0 → 永不到达
        if a <= 1e-12:
            return None

        # 判别式 b² - 4ac
        discriminant = b * b - 4.0 * a * c
        if discriminant < 0.0:
            # 无实数解 → 轨迹不与圆相交 → 不会进入拦截圈
            return None

        root = sqrt(discriminant)

        # 两个解：(-b ± sqrt(discriminant)) / (2a)
        # 取 ≥ 0 的最小值（最早到达时间）
        candidates = [
            value
            for value in ((-b - root) / (2.0 * a), (-b + root) / (2.0 * a))
            if value >= 0.0
        ]
        return min(candidates, default=None)

    # ------------------------------------------------------------------
    # 比例导引拦截时间
    # ------------------------------------------------------------------

    @staticmethod
    def _intercept_time(
        pursuer_position: Vector2,
        target_position: Vector2,
        target_velocity: Vector2,
        pursuer_speed: float,
    ) -> float:
        """
        计算追击者以恒定速度拦截匀速运动目标所需的时间。

        数学原理（比例导引 / PN 简化）：
            求解 |target_position + target_velocity × t - (pursuer_position + pursuer_velocity × t)| = 0
            其中 pursuer_velocity 的方向是自由的，大小固定为 pursuer_speed。

            经过变换得到关于 t 的二次方程：
                a·t² + b·t + c = 0
            其中：
                a = |Vt|² - Vp²
                b = 2 × (relative_position · Vt)
                c = |relative_position|²

        这是经典的比例导引（Proportional Navigation）的一阶近似。
        它假设目标速度恒定、追击者速度大小恒定但方向可变。

        参数：
            pursuer_position: 追击者当前位置
            target_position:  目标当前位置
            target_velocity:  目标速度矢量
            pursuer_speed:    追击者速度大小

        返回：
            预计拦截时间（秒）。如果无法拦截则返回 0.0。
        """
        # 相对位置 = 目标位置 - 追击者位置
        relative = subtract(target_position, pursuer_position)

        # a = |target_velocity|² - pursuer_speed²
        # 如果 a < 0：追击者比目标快 → 一定能追上
        # 如果 a > 0：目标比追击者快 → 可能需要特定角度才能追上
        # 如果 a = 0：速度相等 → 需要特殊处理
        a = (
            target_velocity[0] ** 2
            + target_velocity[1] ** 2
            - pursuer_speed**2
        )

        # b = 2 × (relative_position · target_velocity)
        b = 2.0 * (
            relative[0] * target_velocity[0]
            + relative[1] * target_velocity[1]
        )

        # c = |relative_position|²（初始距离的平方）
        c = relative[0] ** 2 + relative[1] ** 2

        # 已经在目标位置上了
        if c <= 1e-12:
            return 0.0

        # a ≈ 0（追击者和目标速度差不多）的特殊情况：
        # 方程退化为 bt + c = 0 → t = -c/b
        # b ≥ 0 时方程无正解（目标在远离且速度不占优）
        if abs(a) <= 1e-12:
            return 0.0 if b >= 0 else max(0.0, -c / b)

        # 判别式
        discriminant = b * b - 4.0 * a * c
        if discriminant < 0:
            # 无解 → 永远追不上
            return 0.0

        root = discriminant**0.5

        # 取 ≥ 0 的最小解
        candidates = [
            value
            for value in ((-b - root) / (2.0 * a), (-b + root) / (2.0 * a))
            if value >= 0
        ]
        return min(candidates, default=0.0)

    # ------------------------------------------------------------------
    # 待命点计算
    # ------------------------------------------------------------------

    def _idle_station(self, drone_id: str, center: Vector2) -> Vector2:
        """
        计算空闲无人机的待命位置（巡逻点）。

        设计：
            - 待命点均匀分布在以保护中心为圆心、150m 为半径的圆上
            - 无人机编号（从 drone_id 中提取数字）决定分配到哪个待命点
            - station_count 决定待命点的总数（默认 8 个）

        为什么是 150m？
            足够远：不会干扰核心区的正常运作
            足够近：遇到紧急情况可以快速响应（从 150m 飞回中心只需约 3.5 秒）

        为什么空闲无人机要均匀分布而不是集中在一点？
            - 均匀分布提供 360° 的方向覆盖
            - 无论威胁从哪个方向来，总有一架无人机在靠近威胁的方向上
            - 这减少了平均响应时间
        """
        # 从 drone_id 中提取数字部分作为索引
        # 例如 "drone_3" → index=2, "drone_15" → index=14
        digits = "".join(character for character in drone_id if character.isdigit())
        index = max(0, int(digits or 1) - 1)

        # 均匀分布的角度
        angle = 2.0 * pi * (index % self.station_count) / self.station_count
        radius = 150.0

        # 待命点坐标 = 中心 + (radius×cos(angle), radius×sin(angle))
        return (
            center[0] + radius * cos(angle),
            center[1] + radius * sin(angle),
        )
