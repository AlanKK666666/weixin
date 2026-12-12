"""
任务分配算法的配置模块。

========================================================================
模块角色
========================================================================
本模块定义了任务分配系统的全部可调参数，分为三个层次：

  1. 编队需求（FormationRequirement）→ 定义每种响应方式的兵力要求
  2. 粒子群配置（PsoConfig）           → 控制 PSO 优化器的内部行为
  3. 分配配置（AllocationConfig）      → 顶层参数，包含防御区域、时间窗、
                                         惩罚项、子配置等

参数设计遵循"单一事实来源"原则：所有可调数值集中在配置对象中，
算法代码只读取配置而不硬编码任何数值。这使得用户可以通过修改
配置文件或代码中的默认值来快速调整算法行为。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .models import (
    FormationRequirement,
    ResponseMode,
    Vector2,
)

def default_formation_requirements() -> dict[ResponseMode, FormationRequirement]:
    """
    返回三种响应模式的默认编队需求配置。

    ========================================================================
    编队设计的战术考量
    ========================================================================

    每种响应模式对应一组无人机编队，编队定义了所需的最少/最多无人机数
    以及每个位置的战术角色。以下是三种模式的战术设计意图：

    【打击模式（STRIKE）】
    - 需要 2~3 架无人机，从左右两翼和后侧同时拦截
    - 左翼拦截（intercept_left）：从目标的左前方切入
    - 右翼拦截（intercept_right）：从目标的右前方切入
    - 后侧拦截（intercept_rear）：从目标后方跟进堵截
    - 同步窗口 5 秒：三架无人机必须在 5 秒内就位才算有效编队
    - 预期持续时间 20 秒：一次打击行动通常持续 20 秒

    【跟踪模式（TRACK）】
    - 需要 1~2 架无人机进行侦察监视
    - 主观察者（observer_primary）：主要的跟踪监视无人机
    - 辅助观察者（observer_secondary）：辅助监视，提供多角度情报
    - 无同步窗口：跟踪模式对同步性要求较低
    - 预期持续时间 60 秒：跟踪监视通常持续较长时间

    【捕获模式（CAPTURE）】
    - 需要 3~4 架无人机从四个方向包围
    - 北侧围堵（contain_north）：从北面拦截
    - 东侧围堵（contain_east）：从东面拦截
    - 南侧围堵（contain_south）：从南面拦截
    - 西侧围堵（contain_west）：从西面拦截
    - 同步窗口 8 秒：四面包围必须在 8 秒内完成
    - 预期持续时间 40 秒：捕获压制通常需要 40 秒
    """
    return {
        # 打击编队：2~3 架无人机，左右夹击加后方堵截
        ResponseMode.STRIKE: FormationRequirement(
            mode=ResponseMode.STRIKE,
            min_agents=2,  # 最少需要 2 架才能形成有效打击
            max_agents=3,  # 最多 3 架，多了反而可能互相干扰
            roles=("intercept_left", "intercept_right", "intercept_rear"),
            expected_duration=20.0,  # 打击行动预期持续 20 秒
            synchronization_window=5.0,  # 编队成员需要在 5 秒内就位
        ),
        # 跟踪编队：1~2 架无人机进行监视
        ResponseMode.TRACK: FormationRequirement(
            mode=ResponseMode.TRACK,
            min_agents=1,  # 最少 1 架即可开始跟踪
            max_agents=2,  # 最多 2 架提供冗余和多角度观察
            roles=("observer_primary", "observer_secondary"),
            expected_duration=60.0,  # 跟踪任务通常较长
        ),
        # 捕获编队：3~4 架无人机四面包围
        ResponseMode.CAPTURE: FormationRequirement(
            mode=ResponseMode.CAPTURE,
            min_agents=3,  # 至少需要 3 架才能形成包围圈
            max_agents=4,  # 4 架提供全方位封锁
            roles=("contain_north", "contain_east", "contain_south", "contain_west"),
            expected_duration=40.0,
            synchronization_window=8.0,  # 包围需要更宽松的同步窗口
        ),
    }


# =========================================================================
# PsoConfig：粒子群优化算法的参数配置
# =========================================================================


@dataclass(frozen=True)
class PsoConfig:
    """
    粒子群优化（PSO）算法的配置参数。

    ========================================================================
    算法背景
    ========================================================================
    粒子群优化是一种基于群体智能的优化算法，模拟鸟群觅食行为。
    在本系统中，PSO 用于求解"将哪些无人机分配给哪些任务"这个组合优化问题。

    PSO 维护一个粒子群（swarm），每个粒子代表一个候选分配方案。
    粒子在迭代过程中根据自身历史最优位置和群体全局最优位置来调整搜索方向。

    ========================================================================
    参数说明
    ========================================================================
    """

    # --- 群体规模与迭代次数 ---

    swarm_size: int = 28
    """粒子群中的粒子数量。较大的群能更全面探索解空间，但计算开销更大。
    28 是一个经验值，在解质量和计算时间之间取得了较好的平衡。"""

    iterations: int = 45
    """最大迭代次数。每次迭代中所有粒子更新位置和速度。
    45 次迭代通常足以收敛到一个较好的解，同时保持计算在实时性要求内。"""

    # --- 惯性权重（控制搜索的探索/开发平衡）---

    inertia_start: float = 0.9
    """初始惯性权重。较高的惯性使粒子保持较大的步长，有利于全局探索。
    0.9 是经典 PSO 的推荐值，鼓励粒子在搜索早期广泛探索。"""

    inertia_end: float = 0.35
    """最终惯性权重。随着迭代进行，惯性从起始值线性衰减到此值。
    较低的最终惯性使粒子做精细的局部搜索，有利于在已发现的较优区域精确寻优。
    从 0.9 线性降到 0.35 是 PSO 的标准做法（线性递减惯性权重策略）。"""

    # --- 加速系数（控制粒子向历史最优和全局最优靠拢的力度）---

    cognitive_coefficient: float = 1.7
    """认知加速系数（c1）。控制粒子向自身历史最优位置移动的趋势。
    较高的 c1 鼓励每个粒子坚持自己发现的好位置，增强多样性。
    1.7 是一个略低于标准值 2.0 的保守选择，避免过早陷入局部最优。"""

    social_coefficient: float = 1.9
    """社会加速系数（c2）。控制粒子向全局最优位置移动的趋势。
    较高的 c2 鼓励粒子群共享信息和快速收敛到当前已知最优解。
    c1 + c2 ≈ 4 是经典 PSO 的推荐配置，1.7 + 1.9 = 3.6 略低以增加搜索多样性。"""

    # --- 变异与速度限制 ---

    mutation_probability: float = 0.06
    """每个粒子的每个维度发生随机变异的概率。
    变异以低概率随机扰动粒子位置，帮助粒子跳出局部最优解的陷阱。
    0.06（6%）是一个较低的变异率，在保持收敛性的同时增加逃逸能力。"""

    velocity_limit: float = 2.5
    """粒子每个维度的最大速度绝对值。速度限幅防止粒子在一次迭代中
    跳跃过远而错过最优解。2.5 是在 [-1000, 1000] 坐标空间中的合理上限。"""

    # --- 早停条件 ---

    stagnation_iterations: int = 8
    """停滞检测：如果连续 8 次迭代全局最优解没有改善，则提前终止 PSO。
    这避免了在已经收敛后继续浪费计算时间。"""

    # --- 随机种子 ---

    seed: int = 23
    """随机数种子。固定种子使实验结果可复现，便于调试和对比分析。
    若设为 None 则使用系统时钟作为种子。"""

    def __post_init__(self) -> None:
        """创建对象后立即校验参数合法性。使用 __post_init__
        而非 __init__ 是因为 frozen dataclass 不允许自定义 __init__。"""
        if self.swarm_size < 2:
            raise ValueError("pso.swarm_size must be at least 2")
        if self.iterations < 1:
            raise ValueError("pso.iterations must be positive")
        # inertia 必须从高到低递减：起始值 >= 结束值，且结束值不能为负
        if not 0 <= self.inertia_end <= self.inertia_start:
            raise ValueError(
                "pso inertia weights must satisfy 0 <= inertia_end <= inertia_start"
            )
        if self.cognitive_coefficient < 0 or self.social_coefficient < 0:
            raise ValueError("pso acceleration coefficients cannot be negative")
        if not 0 <= self.mutation_probability <= 1:
            raise ValueError("pso.mutation_probability must be in [0, 1]")
        if self.velocity_limit <= 0:
            raise ValueError("pso.velocity_limit must be positive")
        if self.stagnation_iterations < 1:
            raise ValueError("pso.stagnation_iterations must be positive")


# =========================================================================
# AllocationConfig：任务分配算法的顶层配置
# =========================================================================


@dataclass
class AllocationConfig:
    """
    全局任务分配算法的配置参数。

    ========================================================================
    防御区域的三层同心圆模型
    ========================================================================

    系统用三个同心圆定义防御范围（圆心 = protected_center）：

    内层 — 保护区（protected zone）：半径 = protected_radius
        ▸ 绝对不能失守的核心区域
        ▸ 敌方进入此区域即为"防线被突破"
        ▸ 需要不惜一切代价阻止敌方进入

    中层 — 警戒区（warning zone）：半径 = warning_radius
        ▸ 进入此区域的敌方群体会触发紧急响应任务
        ▸ 系统必须立即分配无人机进行拦截
        ▸ 在此区域停留过久（超过 max_warning_zone_dwell_time）也是危险的

    外层 — 离场区（departure zone）：半径 = departure_radius
        ▸ 无人机初始部署在此外层
        ▸ 敌方在此区域外时，威胁较低，可以不急于处理
        ▸ 无人机完成任务后通常返回此区域待命

    ========================================================================
    """

    # --- 防御区域参数 ---

    protected_center: Vector2 = (0.0, 0.0)
    """保护区域的中心坐标。默认原点 (0,0)，代表防御资产的位置。"""

    protected_radius: float = 100.0
    """保护区域半径（米）。敌方进入此半径内即视为防线失守。"""

    warning_radius: float = 1000.0
    """警戒区域半径（米）。敌方进入此半径即需要启动响应任务。"""

    departure_radius: float = 1250.0
    """离场/部署区域半径（米）。无人机在此半径外围待命。"""

    # --- 意图识别参数 ---

    intent_confidence_threshold: float = 0.65
    """意图识别的置信度阈值。只有当敌方意图概率超过此阈值时，
    才认为识别结果可信，才会据此生成对应的响应任务。
    低于此阈值时，系统采取保守策略（默认按侦察意图处理）。"""

    # --- 任务生成参数 ---

    emergency_time_to_protected_area: float = 25.0
    """紧急时间阈值（秒）。如果敌方预计在 25 秒内到达保护区，
    则生成紧急任务，优先级最高。这个值越小越激进（越晚响应），
    越大越保守（越早响应）。"""

    max_warning_zone_dwell_time: float = 60.0
    """警戒区最大停留时间（秒）。敌方在警戒区内停留超过此时间，
    即使未到达保护区，也会触发上级响应。这防止敌方在警戒区徘徊侦察。"""

    default_task_horizon: float = 180.0
    """默认任务时间范围（秒）。任务的时间跨度，超出此时间范围的
    任务被视为远期任务，优先级较低。"""

    # --- 重规划参数 ---

    replanning_period: float = 5.0
    """重规划周期（秒）。系统每 5 秒重新运行一次分配算法，
    根据最新的状态（敌方位置、无人机状态）调整分配方案。"""

    minimum_dwell_time: float = 8.0
    """分配保持时间（秒）。一次分配必须保持至少 8 秒才能执行
    中间切换（避免频繁震荡）。在 8 秒内的重规划会尽量保持原分配不变。"""

    switching_penalty: float = 15.0
    """任务切换惩罚（成本单位）。当一个无人机从当前任务切换到
    另一个任务时，在优化目标函数中增加的惩罚成本。
    设置此惩罚是为了避免"反复横跳"——无人机频繁在任务间切换。"""

    idle_cost: float = 0.2
    """空闲成本（成本单位/秒）。每架空闲无人机每秒的代价。
    促使系统尽可能让所有无人机都有任务，提高资源利用率。"""

    # --- 打击行动参数 ---

    strike_max_extra_agents: int = 3
    """打击行动允许的额外无人机数量。正常打击需要 2~3 架（由编队要求定义），
    但在高威胁场景下，可以额外增援最多 3 架无人机。"""

    strike_effect_radius: float = 200.0
    """打击有效半径（米）。无人机需要在目标 200 米范围内才算
    进入了可执行打击的有效位置。"""

    strike_dwell_time: float = 6.0
    """打击驻留时间（秒）。无人机需要在有效位置维持 6 秒才能完成
    一次有效的打击行动。"""

    strike_min_dwell_time: float = 1.5
    """最小打击驻留时间（秒）。无人机至少需要在有效位置维持 1.5 秒
    执行某种形式的打击。如果驻留时间低于此值，打击被认为无效。"""

    strike_advantage_exponent: float = 1.2
    """打击优势指数。用于计算我方无人机与敌方数量的战力对比。
    指数 > 1 意味着我方需要兵力优势才能有效压制敌方。
    1.2 表示兵力比需要约 1.2:1 的优势。"""

    # --- 捕获行动参数 ---

    capture_radius: float = 85.0
    """捕获行动半径（米）。无人机需要在目标 85 米范围内才算
    到达了有效的捕获/拦截位置。比打击半径更小，因为捕获更需要
    精确的位置控制。"""

    # --- 可选任务参数 ---

    optional_min_completion_gain: float = 1.0
    """可选任务（非紧急任务）的最低完成收益阈值。
    只有当完成一个可选任务带来的收益超过 1.0 时，
    才会分配无人机。低于此值说明完成这个任务不值得。"""

    # --- 子配置 ---

    pso: PsoConfig = field(default_factory=PsoConfig)
    """粒子群优化器的参数配置。使用 default_factory 确保每个
    AllocationConfig 实例拥有独立的 PsoConfig 副本。"""

    formations: dict[ResponseMode, FormationRequirement] = field(
        default_factory=default_formation_requirements
    )
    """响应模式 → 编队需求的映射。key 为响应模式（打击/跟踪/捕获），
    value 为该模式下的编队兵力需求。"""

    # --- 参数校验 ---

    def __post_init__(self) -> None:
        """创建对象后立即校验所有参数的合法性。
        校验规则覆盖防御区域的嵌套关系、时间参数的正负限制、
        打击参数的合理性等。"""
        # 防御区域必须从内到外呈递增关系
        if self.protected_radius <= 0:
            raise ValueError("protected_radius must be positive")
        if self.warning_radius <= self.protected_radius:
            raise ValueError("warning_radius must exceed protected_radius")
        if self.departure_radius <= self.warning_radius:
            raise ValueError("departure_radius must exceed warning_radius")

        if self.max_warning_zone_dwell_time <= 0:
            raise ValueError("max_warning_zone_dwell_time must be positive")

        # 置信度必须在 [0, 1] 范围内
        if not 0 <= self.intent_confidence_threshold <= 1:
            raise ValueError("intent_confidence_threshold must be in [0, 1]")

        # 打击参数校验
        if self.strike_max_extra_agents < 0:
            raise ValueError("strike_max_extra_agents cannot be negative")
        if self.strike_effect_radius <= 0:
            raise ValueError("strike_effect_radius must be positive")
        if self.strike_dwell_time <= 0:
            raise ValueError("strike_dwell_time must be positive")
        if not 0 < self.strike_min_dwell_time <= self.strike_dwell_time:
            raise ValueError(
                "strike_min_dwell_time must be positive and no greater than "
                "strike_dwell_time"
            )
        if self.strike_advantage_exponent < 0:
            raise ValueError("strike_advantage_exponent cannot be negative")

        # 捕获参数校验
        if self.capture_radius <= 0:
            raise ValueError("capture_radius must be positive")

        # 可选任务参数校验
        if self.optional_min_completion_gain < 0:
            raise ValueError("optional_min_completion_gain cannot be negative")
