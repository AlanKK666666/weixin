"""
任务分配系统的核心数据模型（Core Domain Models）。

========================================================================
模块角色
========================================================================
本模块定义了任务分配领域中所有核心概念的数据类型。理解这个模块
是理解整个任务分配系统的基础——后面的引擎、配置、仿真等模块
都在操作这里定义的数据结构。

========================================================================
领域概念层次
========================================================================

  态势感知层（输入）
    ├── EnemyGroup    — 敌方目标群：位置、速度、规模、意图概率
    └── DroneState    — 我方无人机：位置、速度、忙碌状态、当前任务

  决策规划层（核心）
    ├── FormationRequirement — 编队需求：某种响应模式需要多少架/什么角色
    ├── Task          — 任务：将敌方群 + 响应模式 + 编队需求绑定在一起
    ├── Assignment    — 分配决策：将某架无人机分派到某个任务的某个角色
    └── AllocationPlan — 分配方案：一次规划产出的完整决策集合

  执行反馈层（闭环）
    ├── DroneCommand  — 无人机指令：下达给具体无人机的动作命令
    ├── ExecutionFeedback — 执行反馈：告知规划层任务执行的实际结果
    └── AllocationMetrics — 统计指标：衡量整个分配算法的性能

========================================================================
类型别名
========================================================================
Vector2 = tuple[float, float] → 二维坐标点的统一表示
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import hypot
from typing import Mapping

# ---------------------------------------------------------------------------
# 类型别名
# ---------------------------------------------------------------------------

Vector2 = tuple[float, float]
"""二维向量别名：(x 坐标, y 坐标)。所有位置和速度均使用此类型。"""


# =========================================================================
# 枚举类型 — 定义任务分配领域中的状态空间
# =========================================================================


class Intent(str, Enum):
    """
    敌方意图枚举 — 描述敌方群进入防御区域的战略目的。

    在任务分配系统中，敌方意图决定了我方应采取的响应方式。
    系统通过意图识别模块（基于敌方运动轨迹、队形、速度等特征）
    推算出每个敌方群各意图的概率分布，然后选择最可能的意图作为
    任务生成的依据。

    继承 str 的目的是让枚举值可以直接用于字符串比较和 JSON 序列化。
    """

    STRIKE = "strike"
    """打击意图：敌方目标是攻击/摧毁我方的防御资产。
    这是最高威胁级别的意图，需要立即派遣无人机进行打击编队拦截。"""

    RECONNAISSANCE = "reconnaissance"
    """侦察意图：敌方目标是收集我方防御部署的情报。
    威胁级别中等，通常派遣无人机进行跟踪监视即可，
    不需要立即打击。"""

    DECOY = "decoy"
    """诱饵意图：敌方目标是分散我方防御资源、消耗无人机兵力。
    识别出诱饵后应分配最低优先级的响应，避免被诱饵牵制。
    如果识别置信度不足，按侦察意图保守处理。"""

    BLOCKING = "blocking"
    """封锁意图：敌方目标是切断/阻塞特定的通信或补给线路。
    需要根据封锁线方向针对性部署拦截无人机。"""


class ResponseMode(str, Enum):
    """
    响应模式枚举 — 描述我方对敌方群的战术响应方式。

    每种意图通常对应一种最合适的响应模式：
      - STRIKE（打击） ← 应对敌方的打击/封锁意图
      - TRACK（跟踪）  ← 应对敌方的侦察意图
      - CAPTURE（捕获） ← 应对敌方的诱饵或其他需要控制的意图

    响应模式决定了所需的编队类型、无人机数量和角色分工。
    """

    STRIKE = "strike"
    """打击模式：派遣多架无人机从不同方向同时进攻，摧毁或击退敌方群。
    需要左右夹击和后侧堵截的编队协同。"""

    TRACK = "track"
    """跟踪模式：派遣无人机持续监视敌方群的活动。
    兵力需求最少（1~2 架），但持续时间最长。"""

    CAPTURE = "capture"
    """捕获模式：派遣无人机从多个方向包围敌方群，实施封锁控制。
    需要四面包围编队，兵力需求最高（3~4 架），对同步性有严格要求。"""


class TaskStatus(str, Enum):
    """
    任务状态枚举 — 描述任务在其生命周期中所处的阶段。

    任务生命周期流转：
      WAITING → EXECUTING → COMPLETED（正常完成）
                          → FAILED（执行失败）
      WAITING → CANCELLED（外部取消，如敌方已被消灭或离开区域）
    """

    WAITING = "waiting"
    """等待分配：任务已生成但尚未被分配足够的无人机资源。
    此时任务在队列中等待分配引擎为其匹配无人机。"""

    EXECUTING = "executing"
    """执行中：任务已获得足够无人机（满足 min_agents），正在执行中。
    无人机已到达目标位置并开始作战行动。"""

    COMPLETED = "completed"
    """已完成：任务正常完成，敌方群已被有效处置（击毁/击退/捕获成功）。"""

    FAILED = "failed"
    """执行失败：任务未能在截止时间前完成，或执行过程中无人机损失严重。
    失败后需要评估是否需要重新生任务。"""

    CANCELLED = "cancelled"
    """已取消：任务被系统主动取消。常见原因包括：
    - 敌方群已被其他任务处理
    - 敌方群离开了防御区域
    - 出现了更高优先级的紧急任务需要释放无人机资源"""


class FeedbackOutcome(str, Enum):
    """
    执行反馈结果枚举 — 描述一次任务分配执行后的实际效果。

    这是闭环控制的关键：分配引擎下达指令 → 仿真/真实环境执行 →
    返回反馈 → 分配引擎据此调整下一次分配。

    四种结果反映了不同程度的任务进展：
    """

    COMPLETED = "completed"
    """任务完成：敌方群已被成功处置，该任务可以从系统中移除。"""

    FAILED = "failed"
    """任务失败：分配方案执行失败（如无人机在途中损毁、编队无法形成）。
    需要重新规划，可能需要增派无人机或调整策略。"""

    ESCAPED = "escaped"
    """敌方逃脱：敌方群突破防线离开了防御区域。
    系统需要评估是否有新的威胁进入，而不需要为该已逃脱的敌方群继续分配资源。"""

    CONTINUE = "continue"
    """任务继续：行动正在执行中但尚未完成。
    这是最常见的反馈类型，表示一切按计划进行，可以在下次重规划中保持当前分配。"""


class CommandType(str, Enum):
    """
    无人机指令类型枚举 — 定义分配引擎可以向无人机下达的动作命令。

    分配引擎的输出就是一系列这些命令，每条命令针对一架无人机。
    命令类型的设计反映了无人机管理的基本操作：
    """

    ASSIGN = "assign"
    """分配任务：将无人机指派到某个任务的某个角色。
    这是最常见的新指令，无人机将离开当前位置前往任务目标。"""

    HOLD = "hold"
    """保持不动：无人机在原地待命。
    用于以下场景：
    - 无人机空闲，暂无合适任务可以分配
    - 敌方位置/意图不明，暂不贸然行动
    - 作为预留兵力应对可能的突发威胁"""

    REASSIGN = "reassign"
    """重新分配：将无人机从当前任务转移到另一个任务（可能是完全新的任务，
    也可能是同一任务的不同角色）。与 ASSIGN 区别在于 drone 已经在执行
    某个任务，切换会触发 switching_penalty。"""

    RELEASE = "release"
    """释放：解除无人机与当前任务的绑定关系。
    无人机回到空闲状态，可以接受新的 ASSIGN 指令。
    常见于任务完成、任务取消或重新优化分配方案时释放多余的兵力。"""


# =========================================================================
# 核心实体 — 敌我双方的状态表示
# =========================================================================


@dataclass
class DroneState:
    """
    我方无人机状态 — 描述一架无人机的完整运行时状态。

    这是规划层（分配引擎）看到的无人机视图。在实际系统中，
    这些数据来自传感器融合和状态估计，可能包含噪声和误差。

    ========================================================================
    字段详解
    ========================================================================
    """

    drone_id: str
    """无人机唯一标识符，如 "drone_0"、"drone_5"。"""

    position: Vector2
    """无人机当前位置 (x, y)，单位为米。原点通常是保护区域中心。"""

    velocity: Vector2 = (0.0, 0.0)
    """无人机当前速度向量 (vx, vy)，单位为米/秒。
    默认 (0,0) 表示初始静止状态。"""

    effective_speed: float = 20.0
    """有效飞行速度（米/秒）。这是考虑了转弯、加减速之后的
    平均速度，而非瞬时最大速度。20 m/s ≈ 72 km/h。"""

    available: bool = True
    """无人机是否可用。如果无人机被击毁、故障或通信中断，
    此标志设为 False，系统将不再为其分配任务。"""

    current_task_id: str | None = None
    """当前执行的任务 ID。None 表示空闲（无任务）状态。"""

    current_role: str | None = None
    """当前在任务中扮演的角色，如 "intercept_left"。
    角色决定了无人机在编队中的战术位置和行为。
    None 表示无角色（空闲或仅被分配但尚未指定角色）。"""

    assignment_started_at: float | None = None
    """当前分配开始的时间戳（仿真时间，秒）。
    用于计算切换惩罚和最小驻留时间检查。
    None 表示尚未被分配。"""

    completed_task_count: int = 0
    """累计完成任务数。用于统计评估和退役判断。
    每完成一个任务（FeedbackOutcome.COMPLETED）递增 1。"""

    # --- 关键方法 ---

    def eta_to(self, target: Vector2) -> float:
        """
        计算无人机到达目标点的预计时间（Estimated Time of Arrival, ETA）。

        算法：使用简单的匀速直线模型。
          ETA = distance / speed = hypot(dx, dy) / effective_speed

        在实际部署中，ETA 需要考虑更多因素（转弯半径、路径规划等）。
        但在这个分配规划层，匀速直线模型已经足够——分配的目标是
        "宏观决策"而非"微观路径规划"。

        边界情况：
        - 速度为 0 或负数：返回 inf（无穷大），表示永不可能到达
        - 目标点与当前位置重合：返回 0

        参数:
            target: 目标点的坐标 (x, y)
        返回:
            预计到达时间（秒），无法到达时返回 float("inf")
        """
        if self.effective_speed <= 0:
            return float("inf")
        # 使用 hypot 计算欧几里得距离，数值稳定性优于 sqrt(dx*dx + dy*dy)
        return hypot(
            self.position[0] - target[0],
            self.position[1] - target[1],
        ) / self.effective_speed


@dataclass
class EnemyGroup:
    """
    敌方目标群 — 代表一个敌方群体的状态。

    在多架敌方协同行动时，它们构成一个"群"作为最小的作战单位。
    系统以群为单位进行意图识别、威胁评估和任务分配。

    ========================================================================
    字段详解
    ========================================================================
    """

    group_id: str
    """敌方群唯一标识符，如 "enemy_group_0"。"""

    position: Vector2
    """敌方群当前位置 (x, y)，单位为米。"""

    velocity: Vector2
    """敌方群速度向量 (vx, vy)，单位为米/秒。这是群中心的速度。"""

    size: int
    """敌方群中的单位数量。较大的群体威胁更高，需要更多无人机应对。"""

    intent_probabilities: Mapping[Intent, float]
    """意图概率分布：Intent → 概率值 (0~1)。
    例如：{STRIKE: 0.7, RECONNAISSANCE: 0.2, DECOY: 0.1}
    概率之和不一定为 1（存在未知意图）。"""

    threat_level: float = 0.5
    """综合威胁等级（0~1）。由多种因素计算得出：
    群体规模、距离保护区的远近、意图的危险性、移动速度等。
    0.5 是默认中性值。"""

    active: bool = True
    """敌方群是否仍活跃在战场中。若为 False，系统将忽略此群，
    不再为其生成新任务。"""

    neutralized: bool = False
    """是否已被压制/消灭。neutralized=True 表示我方已成功处置此敌方群，
    可以回收相关资源。"""

    controlled: bool = False
    """是否已被控制/捕获。controlled=True 表示捕获编队已成功包围此敌方群，
    后续只需维持包围即可。"""

    # --- 关键方法 ---

    def dominant_intent(self) -> tuple[Intent, float]:
        """
        获取最大的意图及其概率值。

        遍历 intent_probabilities 字典，找到概率值最大的意图。
        这是意图识别模块的核心输出——系统根据最大概率意图来决定
        采取何种响应模式。

        边界情况：
        - 如果概率字典为空（极端情况），则默认返回 RECONNAISSANCE（侦察）
          和概率 0.0，这是一种安全回退策略：不确定意图时按侦察处理。

        返回:
            (主要意图, 对应概率) 的元组
        """
        if not self.intent_probabilities:
            # 回退策略：没有检测到任何意图，保守地按侦察处理
            return Intent.RECONNAISSANCE, 0.0
        # 以概率值为 key 取最大值
        intent = max(self.intent_probabilities, key=self.intent_probabilities.get)
        return intent, float(self.intent_probabilities[intent])

    def distance_to(self, point: Vector2) -> float:
        """
        计算敌方群中心到指定点的欧几里得距离。

        常用于：
          - 判断敌方是否进入警戒区：enemy.distance_to(center) < warning_radius
          - 计算最近的无人机和敌方的距离：enemy.distance_to(drone.position)

        参数:
            point: 目标点坐标
        返回:
            距离（米）
        """
        return hypot(self.position[0] - point[0], self.position[1] - point[1])

    def time_to_radius(self, center: Vector2, radius: float) -> float:
        """
        计算敌方群以当前匀速运动到达指定圆形区域边界的时间。

        ===================================================================
        算法推导（为什么用二次方程）
        ===================================================================

        假设敌方以速度 v=(vx,vy) 做匀速直线运动，当前位置 p=(px,py)，
        目标是以 center=(cx,cy) 为圆心、radius=r 的圆。

        敌方的运动轨迹：
            x(t) = px + vx * t
            y(t) = py + vy * t

        到达圆的条件（距离等于半径）：
            (x(t) - cx)² + (y(t) - cy)² = r²

        代入后展开：
            (px - cx + vx*t)² + (py - cy + vy*t)² = r²

        令 rx = px - cx, ry = py - cy：
            (rx + vx*t)² + (ry + vy*t)² = r²

        展开：
            rx² + 2*rx*vx*t + vx²*t² + ry² + 2*ry*vy*t + vy²*t² = r²

        合并同类项：
            (vx² + vy²) * t² + 2*(rx*vx + ry*vy) * t + (rx² + ry² - r²) = 0

        这是标准的二次方程：a*t² + b*t + c = 0，其中：
            a = vx² + vy²（速度的平方和，即 |v|²）
            b = 2 * (rx*vx + ry*vy)（位置差与速度的点积的两倍）
            c = rx² + ry² - r²（到圆心距离的平方减去半径的平方）

        求解：
            t = (-b ± sqrt(b² - 4ac)) / (2a)

        取 t ≥ 0 的最小实数解（即最早进入圆的时刻）。

        ===================================================================
        特殊情况的处理
        ===================================================================

        1. 敌方已在圆内（c ≤ 0）：t = 0，已经在圈内
        2. 速度为零（a ≈ 0）：敌方静止不动，如果不在圆内则永远到不了
        3. 判别式 < 0：无实数解，敌方运动轨迹完全错过圆（擦边而过）
        4. 两个根都 < 0：敌方正在远离圆，永远到不了

        参数:
            center: 圆心坐标（通常是保护区中心 (0,0)）
            radius: 圆的半径（如 warning_radius、protected_radius）
        返回:
            到达圆边界的最早时间（秒）；永远到不了返回 float("inf")
        """
        # 计算敌方当前位置相对于圆心的偏移
        rx = self.position[0] - center[0]  # x 方向偏移
        ry = self.position[1] - center[1]  # y 方向偏移
        vx, vy = self.velocity  # 解包速度分量

        # 常数项 c = |r|^2 - radius^2
        # c <= 0 意味着敌方当前位置已经在圆的内部
        c = rx * rx + ry * ry - radius * radius
        if c <= 0:
            return 0.0  # 已经在圆内，到达时间为 0

        # 二次项系数 a = |v|^2
        a = vx * vx + vy * vy

        # 一次项系数 b = 2 * (rx*vx + ry*vy)
        # 这个点积反映了敌方速度方向与圆心方向的夹角关系：
        # - 点积 > 0：敌方正在远离圆心 → 可能到不了
        # - 点积 < 0：敌方正在靠近圆心 → 可能很快到达
        b = 2.0 * (rx * vx + ry * vy)

        # 如果速度约为零（1e-12 是一个很小的阈值，处理浮点舍入误差），
        # 且当前位置不在圆内（上一步已排 c≤0），则静止的敌方永远到不了圆心
        if a <= 1e-12:
            return float("inf")  # 静止不动且不在圆内

        # 判别式 D = b² - 4ac
        # D < 0：运动轨迹永远不经过圆（擦边而过或完全偏离）
        discriminant = b * b - 4.0 * a * c
        if discriminant < 0:
            return float("inf")  # 无实数解

        # 求平方根，得到两个可能的解（进入圆和离开圆的时间点）
        root = discriminant**0.5  # sqrt(discriminant)

        # 候选解：t1 = (-b - root) / (2a) 和 t2 = (-b + root) / (2a)
        # 当 b 为负（朝向圆心时），-b 为正，t1 < t2
        # 当 b 为正（远离圆心时），-b 为负，两个解都可能为负
        # 只要 t >= 0 的实数解（未来时刻），选最小的那个
        candidates = [
            t
            for t in ((-b - root) / (2 * a), (-b + root) / (2 * a))
            if t >= 0  # 只保留非负时间（过去的时间没有意义）
        ]
        # 返回最早的有效时间；如果没有（两个都是负的），说明正在远离
        return min(candidates, default=float("inf"))


# =========================================================================
# 编队需求 — 定义每种响应模式的兵力结构
# =========================================================================


@dataclass(frozen=True)
class FormationRequirement:
    """
    编队需求 — 定义一种响应模式需要多少架无人机以及每架的角色。

    编队需求是任务分配中约束条件的核心来源：
      - 一架无人机的物理能力是有限的 → 必须组成编队
      - 编队中每个位置有特定角色 → 角色决定战术行为
      - 编队必须同步形成 → 同步窗口限制到达时间

    frozen=True 意味着此对象创建后不可修改，
    保证编队需求在运行时不会被意外更改。
    """

    mode: ResponseMode
    """所属的响应模式（打击/跟踪/捕获）。"""

    min_agents: int
    """最少需要的无人机数量。只有当至少这么多无人机被分配到
    该任务时，任务才从 WAITING 进入 EXECUTING。"""

    max_agents: int
    """最多允许的无人机数量。超出此数量的无人机无法分配到该任务。
    设置上限是为了防止资源过度集中。"""

    roles: tuple[str, ...]
    """角色列表，如 ("intercept_left", "intercept_right", "intercept_rear")。
    每个角色描述一架无人机在编队中的战术位置和职责。
    角色数量必须等于 max_agents。"""

    expected_duration: float
    """预期任务执行时间（秒）。用于估计资源占用时间，
    影响优先级排序和重规划决策。"""

    synchronization_window: float | None = None
    """编队同步窗口（秒）。编队中最先到达和最迟到达的无人机
    之间的最大时间差。如果无法在此窗口内形成编队，
    任务可能被判定为 FAILED。None 表示无同步要求。"""

    def __post_init__(self) -> None:
        """编队需求的合理性校验。"""
        # min 必须满足 1 ≤ min ≤ max
        if not 1 <= self.min_agents <= self.max_agents:
            raise ValueError("Formation agent bounds must satisfy 1 <= min <= max")
        # 角色数量必须等于最大无人机数量（每个角色对应一架无人机）
        if len(self.roles) != self.max_agents:
            raise ValueError("The number of roles must equal max_agents")
        # 角色不能重复：同一编队中不能有两架无人机扮演相同角色
        if len(set(self.roles)) != len(self.roles):
            raise ValueError("Formation roles must be unique")


# =========================================================================
# 任务 — 将敌方群与响应方案关联起来的核心实体
# =========================================================================


@dataclass
class Task:
    """
    任务 — 任务分配系统中最核心的实体。

    一个任务代表"需要派遣无人机去做的一件事"。每个任务关联：
      - 一个特定的敌方群（group_id：目标是谁）
      - 一种响应模式（mode：怎么做）
      - 一个编队需求（requirement：需要多少无人机/什么角色）
      - 时间约束（deadline、created_at：什么时候必须完成）

    在系统的完整生命周期中，任务经过：生成 → 等待 → 执行 → 完成/失败。
    """

    task_id: str
    """任务唯一标识符，如 "task_0"、"task_enemy_group_3"。"""

    group_id: str
    """任务针对的敌方群 ID。一个敌方群可以对应多个任务
    （如不同时期的重生成任务），但同一时间只有一个活跃任务。"""

    mode: ResponseMode
    """响应模式：打击/跟踪/捕获。决定编队类型和行动策略。"""

    priority: float
    """任务优先级（数值越大越紧急）。计算依据：
      - 敌方到保护区的预计时间（越近越紧急）
      - 敌方意图的危险程度（打击 > 侦察 > 诱饵）
      - 敌方群体的规模和威胁等级
      - 是否已在警戒区超时逗留"""

    deadline: float
    """任务截止时间（仿真时间戳，秒）。必须在此时间之前完成任务。
    超过截止时间的任务被标记为 FAILED。"""

    requirement: FormationRequirement
    """编队需求对象。规定执行此任务需要几架无人机、各什么角色。"""

    created_at: float
    """任务创建时间（仿真时间戳，秒）。用于计算任务已持续的时间。"""

    # --- 状态字段 ---

    status: TaskStatus = TaskStatus.WAITING
    """任务当前状态。初始为 WAITING（等待分配）。"""

    assigned_roles: dict[str, str] = field(default_factory=dict)
    """已赋值的角色映射：无人机 ID → 角色名称。
    例如：{"drone_3": "intercept_left", "drone_7": "intercept_right"}"""

    started_at: float | None = None
    """任务开始执行的时间戳。当 assigned_count >= min_agents 时设置。
    None 表示尚未开始执行。"""

    completed_at: float | None = None
    """任务完成的时间戳。COMPLETED 状态时设置。
    None 表示尚未完成。"""

    # --- 追踪字段（用于调试和分析）---

    generation_reason: str = "new_group"
    """任务生成原因。如 "new_group"（新目标出现）、
    "timeout"（警戒区超时）、"retry"（上次失败重试）等。"""

    terminal_reason: str | None = None
    """任务终止原因。如 "success"、"timeout"、"cancelled" 等。
    None 表示任务尚未终止。"""

    entered_warning_zone: bool = False
    """敌方群是否已进入警戒区。用于触发紧急任务生成。"""

    core_drone_ids: set[str] = field(default_factory=set)
    """核心参与无人机集合。记录哪些无人机曾参与过此任务，
    用于后续重规划时优先考虑（减少切换成本）。"""

    execution_progress_seconds: float = 0.0
    """任务执行进度（已执行秒数）。用于判断任务是否接近完成。"""

    # --- 派生属性（计算字段，不需要存储）---

    @property
    def is_active(self) -> bool:
        """
        任务是否为活跃状态。

        活跃任务 = 等待分配 或 正在执行。
        已经完成、失败或取消的任务不再是活跃的。
        这个属性广泛用于过滤"当前需要关注的任务列表"。
        """
        return self.status in (TaskStatus.WAITING, TaskStatus.EXECUTING)

    @property
    def assigned_count(self) -> int:
        """
        已分配且已赋角色的无人机数量。

        与 assigned_roles 字典的长度绑定。
        assigned_roles 中的每一条记录意味着"一架无人机已被指派到
        该任务的某个角色"，但无人机可能还在途中。
        """
        return len(self.assigned_roles)

    @property
    def is_satisfied(self) -> bool:
        """
        任务是否已满足最低编队需求。

        即：已分配无人机数 >= 编队最低需求数。
        满足最低要求的任务可以从 WAITING 进入 EXECUTING。
        但不一定意味着所有 max_agents 位置都已填满。
        """
        return self.assigned_count >= self.requirement.min_agents


# =========================================================================
# 分配决策 — 分配引擎的输出结果
# =========================================================================


@dataclass(frozen=True)
class Assignment:
    """
    分配记录 — 将一个无人机与一个任务的一个角色绑定。

    一个 Assignment 是分配引擎做出的一个具体决策。"frozen=True"
    确保决策一旦做出就不可更改，后续调整需要创建新的 Assignment。
    """

    drone_id: str
    """被分配的无人机 ID。"""

    task_id: str
    """被分配到的任务 ID。"""

    role: str
    """无人机在此任务编队中扮演的角色。"""

    eta: float
    """预计到达目标的时间（秒）。基于无人机的有效速度和直线距离计算。"""

    command: CommandType
    """分配指令的类型：首次分配（ASSIGN）还是重新分配（REASSIGN）。"""

    planned_start: float
    """计划的开始执行时间戳（仿真时间，秒）。
    考虑了 ETA 和编队同步窗口。"""

    planned_deadline: float
    """计划的完成截止时间戳（仿真时间，秒）。
    = planned_start + 编队预期持续时间。"""


@dataclass(frozen=True)
class DroneCommand:
    """
    无人机指令 — 分配引擎下达给无人机的原子级操作。

    与 Assignment 不同，DroneCommand 是"给无人机的指令"，
    而 Assignment 是"分配决策的记录"。一个 Decision 可能对应
    多条 Command（如果涉及多架无人机的批量操作）。

    frozen=True 保证指令的不可变性。
    """

    drone_id: str
    """目标无人机 ID。"""

    command: CommandType
    """指令类型：ASSIGN / HOLD / REASSIGN / RELEASE。"""

    task_id: str | None = None
    """关联的任务 ID。HOLD 和 RELEASE 指令不需要任务 ID（为 None）。"""

    role: str | None = None
    """无人机在此任务中的角色。HOLD 和 RELEASE 指令不需要角色（为 None）。"""


@dataclass(frozen=True)
class UnmetTask:
    """
    未满足任务 — 因资源不足而无法完全分配的任务。

    在资源受限的情况下，不是所有任务都能被完全满足。
    UnmetTask 记录了哪些任务因为什么原因未能满足需求，
    用于分析资源瓶颈和调整优先级策略。
    """

    task_id: str
    """未满足的任务 ID。"""

    required: int
    """任务要求的最少无人机数量（来自编队需求的 min_agents）。"""

    assigned: int
    """实际分配到的无人机数量。assigned < required。"""

    priority: float
    """任务的优先级（来自 Task.priority）。"""

    reason: str
    """未满足的原因，如 "insufficient_drones"（无人机数量不足）、
    "deadline_too_tight"（截止时间太紧无法到达）等。"""


@dataclass
class AllocationPlan:
    """
    分配方案 — 一次重规划周期产出的完整决策集合。

    AllocationPlan 是分配引擎（DynamicAllocationEngine.allocate）
    的输出，包含：
      - 生成的 Assignment 列表（哪些无人机被分配给哪些任务）
      - 未满足的任务列表（资源不够只能部分满足）
      - 无人机指令列表（ASSIGN/HOLD/REASSIGN/RELEASE）

    方案会传递给执行层，执行层根据指令驱动仿真或真实无人机。
    """

    timestamp: float
    """方案生成的时间戳（仿真时间，秒）。标记方案的有效时刻。"""

    reason: str
    """触发本次重规划的原因，如 "periodic_replan"（周期重规划）、
    "new_enemy_group"（新敌方群出现）、"task_failed"（任务失败）等。"""

    assignments: list[Assignment]
    """本次重规划生成的分配记录列表。每条记录表示一个分配决策。"""

    unmet_tasks: list[UnmetTask]
    """无法满足的任务列表。提供了资源短缺的诊断信息。"""

    commands: list[DroneCommand] = field(default_factory=list)
    """需要下发给无人机的指令列表。根据 assignments 与当前状态的差异
    生成：已保持的不变 → 新分配生成 ASSIGN → 需要改的生成 REASSIGN
    → 多余的生成 RELEASE → 空闲的生成 HOLD。"""

    objective: tuple[float, float, float] | None = None
    """优化目标函数的分解值（如有的话）。None 表示未计算。
    可能的形式：(总成本, 完成收益, 惩罚项) 三元组。"""

    solve_time_seconds: float = 0.0
    """求解本次分配所用的计算时间（秒）。用于性能监控。
    0.0 表示未测量。"""

    def by_drone(self) -> dict[str, Assignment]:
        """
        按无人机 ID 索引分配记录。

        遍历所有 assignments，建立 drone_id → Assignment 的映射字典。
        这个索引方便后续"按无人机查找其当前任务"的操作。

        返回:
            字典 {drone_id: Assignment}
        """
        return {assignment.drone_id: assignment for assignment in self.assignments}


# =========================================================================
# 闭环反馈 — 执行结果回到规划层的桥梁
# =========================================================================


@dataclass(frozen=True)
class ExecutionFeedback:
    """
    执行反馈 — 执行层（仿真/真实环境）向规划层汇报的任务执行结果。

    这是"闭环控制"的核心：规划层下达 AllocationPlan → 执行层驱动
    无人机执行 → 执行层返回 ExecutionFeedback → 规划层根据反馈调整
    下一次的分配方案。

    frozen=True 保证反馈数据的完整性：执行层不能篡改已完成的历史记录。
    """

    task_id: str
    """汇报的任务 ID。规划层根据此 ID 匹配到对应的 Task。"""

    outcome: FeedbackOutcome
    """执行结果：完成/失败/逃脱/继续。"""

    timestamp: float
    """反馈产生的时间戳（仿真时间，秒）。"""

    drone_positions: Mapping[str, Vector2] = field(default_factory=dict)
    """反馈时各无人机的实际位置。用于更新规划层的无人机状态估计。
    格式：{drone_id: (x, y)}"""

    reason: str = ""
    """补充说明。如失败原因："formation_sync_timeout"、
    "drone_destroyed"、"enemy_too_fast" 等。"""


# =========================================================================
# 性能指标 — 统计分配算法的运行效果
# =========================================================================


@dataclass
class AllocationMetrics:
    """
    分配算法性能统计指标。

    这些指标在仿真运行过程中累计更新，最终用于评估
    不同算法配置的效果对比。
    """

    # --- 基本计数统计 ---

    replanning_count: int = 0
    """重规划总次数。每次调用 allocate 方法递增。"""

    completed_tasks: int = 0
    """成功完成的任务数。"""

    failed_tasks: int = 0
    """执行失败的任务数。"""

    cancelled_tasks: int = 0
    """被取消的任务数。"""

    reassignment_count: int = 0
    """重新分配的次数（REASSIGN 指令数）。"""

    release_count: int = 0
    """释放次数（RELEASE 指令数）。"""

    reused_assignment_count: int = 0
    """复用分配的次数（在上次方案中已存在、本次保持不变的分配数）。"""

    assignment_command_count: int = 0
    """下达的分配指令总数（ASSIGN + REASSIGN）。"""

    protection_breach_count: int = 0
    """防线突破次数（敌方进入保护区的次数）。最重要的安全指标！"""

    # --- 累积时间统计 ---

    total_idle_drone_time: float = 0.0
    """所有无人机空闲时间的总和（秒）。(每架无人机的空闲时间累加)"""

    total_unmet_task_time: float = 0.0
    """任务等待分配的总时间（秒）。(所有任务从创建到开始执行的等待时间累加)"""

    total_solve_time_seconds: float = 0.0
    """求解累计计算时间（秒）。所有 replanning 周期的求解时间之和。"""

    # --- 派生指标 ---

    @property
    def average_solve_time_seconds(self) -> float:
        """
        平均每次求解时间。

        计算公式：total_solve_time_seconds / replanning_count。
        这是衡量算法实时性的关键指标：
        - 如果平均求解时间接近或超过 replanning_period，说明算法跟不上
        - 理想情况下平均求解时间远小于 replanning_period

        返回:
            平均求解时间（秒）；如果从未重规划过，返回 0.0
        """
        if self.replanning_count == 0:
            return 0.0
        return self.total_solve_time_seconds / self.replanning_count

    @property
    def reuse_rate(self) -> float:
        """
        分配复用率。

        计算公式：reused_assignment_count / assignment_command_count。

        这个指标反映了分配的稳定性：
        - 高复用率（接近 1）：分配方案稳定，无人机很少被重新分配
        - 低复用率（接近 0）：分配方案频繁变化，可能使无人机"奔波"

        算法的 switching_penalty 参数就是为了提高这个指标。

        返回:
            复用率 [0, 1]；如果没有分配过，返回 0.0
        """
        if self.assignment_command_count == 0:
            return 0.0
        return self.reused_assignment_count / self.assignment_command_count
