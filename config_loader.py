"""
YAML 配置文件加载器（Configuration Loader）。

========================================================================
模块角色
========================================================================
本模块负责从磁盘上的 YAML 配置文件加载系统参数，将其解析为
Python 配置对象（AllocationConfig、ClosedLoopConfig 等）。

这样设计的好处：
  1. 可复现：用同样的配置文件运行多次实验，得到一致结果
  2. 可维护：修改参数不需要改代码，只需编辑 YAML 文件
  3. 可对比：可以为不同实验创建不同配置文件，方便 A/B 测试
  4. 可校验：加载时进行全面的一致性检查，避免错误配置进入运行

========================================================================
文件结构
========================================================================

配置文件位于一个目录中，包含两个 YAML 文件：

  simulation.yaml  — 仿真环境参数
    ├── runtime      — 运行参数（时长、步长、渲染间隔、随机种子）
    ├── zones        — 防御区域半径（保护区/警戒区/离场区）
    ├── fleet        — 舰队规模（我方数量、敌方数量、敌方群数量）
    ├── kinematics   — 运动学参数（我方/敌方的最大速度/加速度）
    ├── observation  — 观测噪声（位置噪声、速度噪声、遗漏概率）
    ├── execution    — 行动执行参数（打击半径、捕获参数等）
    └── behavior     — 敌方行为参数（行为库、强制行为样式）

  algorithm.yaml     — 分配算法参数
    ├── allocator           — 分配器类型（greedy/exact/pso）
    ├── intent_recognition  — 意图识别参数
    ├── task_generation     — 任务生成参数
    ├── replanning          — 重规划参数
    ├── pso                 — PSO 参数
    └── formations          — 编队需求配置

========================================================================
加载流程
========================================================================

  load_project_configuration(config_dir)
    │
    ├── 1. _load_yaml("simulation.yaml")   → 仿真原始数据
    ├── 2. _load_yaml("algorithm.yaml")    → 算法原始数据
    ├── 3. _check_keys() → 校验顶层键的合法性
    ├── 4. 逐段提取并校验子结构
    ├── 5. 类型转换（str → int/float）
    ├── 6. 构建 ClosedLoopConfig（仿真配置对象）
    ├── 7. 构建 FormationRequirement × 3（三种编队）
    ├── 8. 构建 PsoConfig（PSO 参数）
    ├── 9. 构建 AllocationConfig（分配算法配置）
    └──10. 组装 ProjectConfiguration → 返回
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .config import AllocationConfig, PsoConfig
from .models import FormationRequirement, ResponseMode
from .simulation import ClosedLoopConfig


# =========================================================================
# ProjectConfiguration — 一个完整项目的所有配置的总和
# =========================================================================


@dataclass(frozen=True)
class ProjectConfiguration:
    """
    项目配置 — 聚合仿真配置与算法配置的顶层容器。

    一个项目对应一个完整的实验场景。此对象一旦创建即不可变（frozen=True），
    保证整个运行过程中配置不会被意外修改，有利于实验的可靠性。

    属性:
        simulation: 仿真环境配置（时间步长、运动学、噪声等参数）
        allocation: 任务分配算法配置（区域大小、时间窗、惩罚项等）
        allocator: 分配器类型字符串（"greedy" / "exact" / "pso"）
        output_path: 仿真结果输出目录路径
        seed: 随机数种子（0~1000），用于可复现性
    """

    simulation: ClosedLoopConfig
    """仿真环境的全部配置参数。控制仿真的时间步长、无人机/
    敌方运动学模型、传感器噪声模型等。"""

    allocation: AllocationConfig
    """任务分配算法的全部配置参数。包含防御区域定义、
    PSO 优化器参数、编队需求等。"""

    allocator: str
    """分配器类型："greedy"（贪心）、"exact"（精确求解）或 "pso"（粒子群）。
    字符串而非枚举是为了方便从 YAML 直接映射。"""

    output_path: str
    """仿真输出目录路径。仿真运行结束后，结果文件、图表、日志
    等都将写入此目录。"""

    seed: int
    """全局随机种子。控制仿真中的所有随机行为：
    敌方初始位置、运动轨迹、观测噪声等。固定种子保证实验可复现。"""


# =========================================================================
# YAML 加载与校验工具函数
# =========================================================================


def _mapping(value: Any, path: str) -> dict[str, Any]:
    """
    类型断言：确保 value 是一个字典（YAML 中的映射）。

    这是一个防御性检查。如果 YAML 文件中某个 key 的值不是映射类型
    （例如是字符串或列表），后续的 key 访问会抛出难以理解的 KeyError。
    这里的提前检查会给出明确的错误路径和原因。

    参数:
        value: 从 YAML 解析出的任意值
        path: 当前在 YAML 结构中的位置路径（如 "simulation.runtime"）
    返回:
        类型确认后的字典
    抛出:
        ValueError: 如果 value 不是字典类型
    """
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a YAML mapping")
    return value


def _check_keys(
    mapping: dict[str, Any],
    allowed: set[str],
    path: str,
    required: set[str] | None = None,
) -> None:
    """
    字典键的合法性校验：检查是否有未知键或缺失必需键。

    这是配置文件正确性的两道防线：
      1. 未知键检测：如果用户拼错了配置项名称（如 "iterations" 拼成
         "itetations"），系统会报错指出，避免配置静默失效。
      2. 缺失键检测：必备参数必须由用户显式提供，不依赖隐式默认值。

    参数:
        mapping: 待校验的字典
        allowed: 允许出现的所有键名集合
        path: 当前校验位置路径（用于错误消息）
        required: 必需出现的键名集合。默认为 None，此时用 allowed 替代
                  （即所有 allowed 键都是必需的）
    抛出:
        ValueError: 如果存在未知键或缺失键
    """
    # 检查未知键
    unknown = set(mapping) - allowed
    if unknown:
        raise ValueError(f"Unknown keys in {path}: {sorted(unknown)}")
    # 检查缺失键（required 为空时默认全部 allowed 都是必需的）
    missing = (required or allowed) - set(mapping)
    if missing:
        raise ValueError(f"Missing keys in {path}: {sorted(missing)}")


def _load_yaml(path: Path) -> dict[str, Any]:
    """
    安全地加载一个 YAML 文件并返回解析后的字典。

    使用 yaml.safe_load 而非 yaml.load，原因是安全：safe_load 不支持
    自定义 Python 对象反序列化，可以防止恶意 YAML 文件执行任意代码。

    参数:
        path: YAML 文件的路径对象
    返回:
        解析后的数据字典
    抛出:
        FileNotFoundError: 文件不存在
        ValueError: 文件内容是空的或不是映射类型
    """
    # 文件存在性检查
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    # 使用 utf-8 编码读取，确保中文路径和工作正常
    with path.open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    # 安全加载后，验证顶层结构必须是映射类型
    return _mapping(data, path.name)


# =========================================================================
# 编队需求解析
# =========================================================================


def _formation(
    data: dict[str, Any],
    mode: ResponseMode,
    path: str,
) -> FormationRequirement:
    """
    从 YAML 数据中构建编队需求对象。

    将 YAML 字典中的原始值（字符串/数字）转换为强类型的
    FormationRequirement 对象。

    参数:
        data: YAML 中编队配置的原始字典，结构如：
              {"min_agents": 2, "max_agents": 3, "roles": ["left","right","rear"],
               "expected_duration": 20.0, "synchronization_window": 5.0}
        mode: 此编队对应的响应模式
        path: 配置位置路径（用于错误消息）
    返回:
        构造好的 FormationRequirement 对象
    """
    # 允许的键名清单
    allowed = {
        "min_agents",
        "max_agents",
        "roles",
        "expected_duration",
        "synchronization_window",
        "base_radius",
        "min_radius",
        "contraction_rate",
        "approach_contraction_rate",
        "close_contraction_rate",
        "enclose_contraction_rate",
        "approach_tolerance",
        "close_tolerance",
        "enclose_tolerance",
        "close_distance_ratio",
        "close_distance_scale",
    }
    # 基础键仍为必需项；其余为可选外置参数
    required = {
        "min_agents",
        "max_agents",
        "roles",
        "expected_duration",
        "synchronization_window",
    }
    # 校验字典键的合法性
    _check_keys(data, allowed, path, required=required)

    # 解析 roles 字段：必须是字符串列表
    roles = data["roles"]
    if not isinstance(roles, list) or not all(isinstance(item, str) for item in roles):
        raise ValueError(f"{path}.roles must be a list of strings")

    # synchronization_window 可以为 None（没有同步要求）
    synchronization_window = data["synchronization_window"]

    # 使用显式的 int()/float() 转换，确保类型正确
    # 注意 YAML 库可能将 "3" 保留为字符串，需要显式转换
    return FormationRequirement(
        mode=mode,
        min_agents=int(data["min_agents"]),
        max_agents=int(data["max_agents"]),
        roles=tuple(roles),
        expected_duration=float(data["expected_duration"]),
        synchronization_window=(
            None  # 保持 None
            if synchronization_window is None
            else float(synchronization_window)  # 非 None 则转为浮点数
        ),
    )


# =========================================================================
# 主加载函数 — 整个配置系统的入口
# =========================================================================


def load_project_configuration(config_dir: str | Path) -> ProjectConfiguration:
    """
    从指定的配置文件目录加载完整的项目配置。

    这是整个配置系统的入口函数。它将两个 YAML 文件（simulation.yaml
    和 algorithm.yaml）解析为一个统一的 ProjectConfiguration 对象。

    ========================================================================
    加载与校验流程
    ========================================================================

    1. 路径解析 — 将字符串路径转为 Path 对象
    2. 加载原始数据 — 分别加载两个 YAML 文件
    3. 顶层键校验 — 验证两个文件中必须包含预期的配置段
    4. 子段提取 — 逐段提取并校验每个配置小节
    5. 类型转换 — 将 YAML 中的字符串/数字显式转为所需的 Python 类型
    6. 对象构建 — 创建 ClosedLoopConfig、AllocationConfig 等对象
    7. 种子处理 — 如果种子为 None，则随机生成一个
    8. 组装返回 — 将各部分组合成 ProjectConfiguration

    ========================================================================
    参数
    ========================================================================
    config_dir: 配置文件目录路径。该目录下必须包含 simulation.yaml
                和 algorithm.yaml 两个文件。

    ========================================================================
    返回
    ========================================================================
    ProjectConfiguration: 完整的项目配置对象，可直接用于初始化仿真和引擎。

    ========================================================================
    异常
    ========================================================================
    FileNotFoundError: 配置文件目录不存在或缺少必要的 YAML 文件
    ValueError: 配置数据格式不正确或数值超出合理范围
    """
    # ---- 步骤 1：路径标准化 ----
    # 无论传入字符串还是 Path 对象，统一转为 Path 处理
    config_dir = Path(config_dir)

    # ---- 步骤 2：加载原始 YAML 数据 ----
    # 分别加载两个配置文件，但尚未做任何类型转换
    simulation_data = _load_yaml(config_dir / "simulation.yaml")
    algorithm_data = _load_yaml(config_dir / "algorithm.yaml")

    # ---- 步骤 3：顶层键校验 ----
    # 确保两个文件的结构符合预期，不包含未知的顶层节点
    _check_keys(
        simulation_data,
        {
            "runtime",  # 运行参数
            "zones",  # 防御区域
            "fleet",  # 舰队规模
            "kinematics",  # 运动学
            "observation",  # 观测噪声
            "execution",  # 行动执行
            "behavior",  # 敌方行为
        },
        "simulation.yaml",
    )
    _check_keys(
        algorithm_data,
        {
            "allocator",  # 分配器类型
            "intent_recognition",  # 意图识别
            "task_generation",  # 任务生成
            "replanning",  # 重规划
            "pso",  # PSO 参数
            "formations",  # 编队配置
        },
        "algorithm.yaml",
    )

    # ---- 步骤 4：子段逐级提取 ----
    # simulation.yaml 的各子段
    runtime = _mapping(simulation_data["runtime"], "simulation.runtime")
    zones = _mapping(simulation_data["zones"], "simulation.zones")
    fleet = _mapping(simulation_data["fleet"], "simulation.fleet")

    # enemy_initialization 是 fleet 下的嵌套映射
    enemy_initialization = _mapping(
        fleet.get("enemy_initialization"),
        "simulation.fleet.enemy_initialization",
    )

    # kinematics 包含两个子映射：friendly 和 enemy
    kinematics = _mapping(simulation_data["kinematics"], "simulation.kinematics")
    friendly = _mapping(kinematics.get("friendly"), "simulation.kinematics.friendly")
    enemy = _mapping(kinematics.get("enemy"), "simulation.kinematics.enemy")

    observation = _mapping(simulation_data["observation"], "simulation.observation")
    execution = _mapping(simulation_data["execution"], "simulation.execution")
    behavior = _mapping(simulation_data["behavior"], "simulation.behavior")

    # ---- 步骤 5：校验每个子段的键 ----
    # 确保每个配置小节中只有预期的键且所有必需键都存在

    # 运行参数校验
    _check_keys(
        runtime,
        {"seed", "max_time", "dt", "render_interval", "output"},
        "simulation.runtime",
    )
    # 防御区域参数校验
    _check_keys(
        zones,
        {"protected_radius", "warning_radius", "departure_radius"},
        "simulation.zones",
    )
    # 舰队参数校验
    _check_keys(
        fleet,
        {
            "friendly_count",
            "enemy_count",
            "enemy_group_count",
            "enemy_initialization",
        },
        "simulation.fleet",
    )
    # 敌方初始化参数校验
    _check_keys(
        enemy_initialization,
        {
            "min_radius",
            "max_radius",
            "angular_jitter",
            "formation_radius",
        },
        "simulation.fleet.enemy_initialization",
    )
    # 运动学参数校验
    _check_keys(
        kinematics,
        {"friendly", "enemy"},
        "simulation.kinematics",
    )
    _check_keys(
        friendly,
        {"max_speed", "max_acceleration"},
        "simulation.kinematics.friendly",
    )
    _check_keys(
        enemy,
        {"speed_scale", "max_speed", "max_acceleration"},
        "simulation.kinematics.enemy",
    )
    # 观测噪声参数校验
    _check_keys(
        observation,
        {"position_noise", "velocity_noise", "dropout_probability"},
        "simulation.observation",
    )
    # 行动执行参数校验
    _check_keys(
        execution,
        {
            "strike_effect_radius",
            "strike_dwell_time",
            "strike_min_dwell_time",
            "strike_advantage_exponent",
            "strike_intercept_radius_ratio",
            "capture_slot_tolerance",
            "capture_dwell_time",
        },
        "simulation.execution",
    )
    # 行为参数校验
    _check_keys(
        behavior,
        {"library", "forced_styles", "forced_by_intent"},
        "simulation.behavior",
    )

    # ---- 步骤 6：行为参数的特殊解析 ----
    # forced_styles 是一个字符串列表，而非映射
    forced_styles = behavior["forced_styles"]
    if not isinstance(forced_styles, list):
        raise ValueError("simulation.behavior.forced_styles must be a list")

    # forced_by_intent 是一个映射：Intent → behavior_style
    forced_by_intent = _mapping(
        behavior["forced_by_intent"],
        "simulation.behavior.forced_by_intent",
    )

    # ---- 步骤 7：算法数据子段 ----
    intent = _mapping(
        algorithm_data["intent_recognition"],
        "algorithm.intent_recognition",
    )
    task_generation = _mapping(
        algorithm_data["task_generation"],
        "algorithm.task_generation",
    )
    replanning = _mapping(
        algorithm_data["replanning"],
        "algorithm.replanning",
    )
    pso = _mapping(
        algorithm_data["pso"],
        "algorithm.pso",
    )
    formations = _mapping(
        algorithm_data["formations"],
        "algorithm.formations",
    )

    # ---- 步骤 8：算法子段键校验 ----
    _check_keys(
        intent,
        {"confidence_threshold"},
        "algorithm.intent_recognition",
    )
    _check_keys(
        task_generation,
        {
            "emergency_time_to_protected_area",
            "max_warning_zone_dwell_time",
            "default_task_horizon",
            "strike_max_extra_agents",
            "optional_min_completion_gain",
        },
        "algorithm.task_generation",
    )
    _check_keys(
        replanning,
        {"period", "minimum_dwell_time", "switching_penalty", "idle_cost"},
        "algorithm.replanning",
    )
    _check_keys(
        pso,
        {
            "swarm_size",
            "iterations",
            "inertia_start",
            "inertia_end",
            "cognitive_coefficient",
            "social_coefficient",
            "mutation_probability",
            "velocity_limit",
            "stagnation_iterations",
            "seed",
        },
        "algorithm.pso",
    )
    _check_keys(
        formations,
        {"strike", "track", "capture"},
        "algorithm.formations",
    )

    # ---- 步骤 9：分配器类型校验 ----
    # 必须是三者之一：greedy / exact / pso
    allocator = str(algorithm_data["allocator"])
    if allocator not in {"greedy", "exact", "pso"}:
        raise ValueError(
            'algorithm.allocator must be "greedy", "exact", or "pso"'
        )

    # ---- 步骤 10：随机种子处理 ----
    # 如果配置中 seed 为 null/None，则使用 random 模块生成一个随机种子
    seed_value = runtime["seed"]
    seed = random.randint(0, 1000) if seed_value is None else int(seed_value)

    # ---- 步骤 11：提取易用的中间变量 ----
    group_count = fleet["enemy_group_count"]  # 敌方群数量
    dwell_time = float(task_generation["max_warning_zone_dwell_time"])  # 驻留时间

    # =====================================================================
    # 步骤 12：构建 ClosedLoopConfig（仿真配置对象）
    # =====================================================================
    # 将 YAML 中分散子段的参数汇聚到一个统一的仿真配置对象中。
    # 这里的类型转换是最关键的一步：YAML 解析出的值可能是 str/int/float，
    # 必须显式转换确保 Python 类型正确。

    simulation = ClosedLoopConfig(
        # --- 运行参数 ---
        dt=float(runtime["dt"]),  # 仿真时间步长（秒）
        max_time=float(runtime["max_time"]),  # 最大仿真时长（秒）
        render_interval=float(runtime["render_interval"]),  # 渲染间隔（步）

        # --- 观测噪声 ---
        observation_position_noise=float(observation["position_noise"]),
        observation_velocity_noise=float(observation["velocity_noise"]),
        observation_dropout_probability=float(observation["dropout_probability"]),

        # --- 我方运动学 ---
        friendly_max_speed=float(friendly["max_speed"]),
        friendly_max_acceleration=float(friendly["max_acceleration"]),

        # --- 敌方运动学 ---
        enemy_speed_scale=float(enemy["speed_scale"]),
        enemy_max_speed=float(enemy["max_speed"]),
        enemy_max_acceleration=float(enemy["max_acceleration"]),

        # --- 时间与区域 ---
        max_warning_zone_dwell_time=dwell_time,  # 警戒区最大停留时间
        protected_radius=float(zones["protected_radius"]),
        warning_radius=float(zones["warning_radius"]),
        departure_radius=float(zones["departure_radius"]),

        # --- 打击行动 ---
        strike_effect_radius=float(execution["strike_effect_radius"]),
        strike_dwell_time=float(execution["strike_dwell_time"]),
        strike_min_dwell_time=float(execution["strike_min_dwell_time"]),
        strike_advantage_exponent=float(execution["strike_advantage_exponent"]),
        strike_intercept_radius_ratio=float(execution["strike_intercept_radius_ratio"]),

        # --- 捕获行动 ---
        capture_slot_tolerance=float(execution["capture_slot_tolerance"]),
        capture_dwell_time=float(execution["capture_dwell_time"]),

        # --- 舰队规模 ---
        enemy_count=int(fleet["enemy_count"]),  # 敌方总数
        friendly_count=int(fleet["friendly_count"]),  # 我方总数

        # --- 敌方初始部署 ---
        enemy_initial_radius_min=float(enemy_initialization["min_radius"]),
        enemy_initial_radius_max=float(enemy_initialization["max_radius"]),
        enemy_initial_angular_jitter=float(enemy_initialization["angular_jitter"]),
        enemy_initial_formation_radius=float(enemy_initialization["formation_radius"]),

        # --- 随机与行为 ---
        seed=seed,
        enemy_group_count=None if group_count is None else int(group_count),
        behavior_library=str(behavior["library"]),
        # 将 Intent → behavior 映射转为字符串键/值对
        forced_behavior_by_intent={
            str(key): str(value) for key, value in forced_by_intent.items()
        },
        forced_behavior_styles=tuple(str(item) for item in forced_styles),
    )

    # =====================================================================
    # 步骤 13：构建编队需求（FormationRequirement × 3）
    # =====================================================================
    # 从 YAML 的 formations 段中解析三种编队需求。
    # 每种编队对应一种响应模式（打击/跟踪/捕获）。

    formation_requirements = {
        ResponseMode.STRIKE: _formation(
            _mapping(formations["strike"], "algorithm.formations.strike"),
            ResponseMode.STRIKE,
            "algorithm.formations.strike",
        ),
        ResponseMode.TRACK: _formation(
            _mapping(formations["track"], "algorithm.formations.track"),
            ResponseMode.TRACK,
            "algorithm.formations.track",
        ),
        ResponseMode.CAPTURE: _formation(
            _mapping(formations["capture"], "algorithm.formations.capture"),
            ResponseMode.CAPTURE,
            "algorithm.formations.capture",
        ),
    }

    # =====================================================================
    # 步骤 14：构建 AllocationConfig（分配算法配置）
    # =====================================================================
    # 将算法参数从 YAML 映射到 AllocationConfig 对象。
    # 区域参数从已经解析好的 simulation 对象中获取（避免重复定义），
    # 其他参数从 algorithm_data 的各子段获取。

    allocation = AllocationConfig(
        # 防御区域（复用 simulation 对象中的值，保持一致性）
        protected_radius=simulation.protected_radius,
        warning_radius=simulation.warning_radius,
        departure_radius=simulation.departure_radius,

        # 意图识别
        intent_confidence_threshold=float(intent["confidence_threshold"]),

        # 任务生成
        emergency_time_to_protected_area=float(
            task_generation["emergency_time_to_protected_area"]
        ),
        max_warning_zone_dwell_time=dwell_time,
        default_task_horizon=float(task_generation["default_task_horizon"]),
        strike_max_extra_agents=int(task_generation["strike_max_extra_agents"]),
        optional_min_completion_gain=float(
            task_generation["optional_min_completion_gain"]
        ),

        # 重规划
        replanning_period=float(replanning["period"]),
        minimum_dwell_time=float(replanning["minimum_dwell_time"]),
        switching_penalty=float(replanning["switching_penalty"]),
        idle_cost=float(replanning["idle_cost"]),

        # 打击行动（复用 simulation 对象）
        strike_effect_radius=simulation.strike_effect_radius,
        strike_dwell_time=simulation.strike_dwell_time,
        strike_min_dwell_time=simulation.strike_min_dwell_time,
        strike_advantage_exponent=simulation.strike_advantage_exponent,

        # 捕获行动
        capture_radius=float(
            execution["capture_slot_tolerance"]
        ),  # 用捕获槽容忍度作为捕获半径

        # PSO 优化器配置
        pso=PsoConfig(
            swarm_size=int(pso["swarm_size"]),
            iterations=int(pso["iterations"]),
            inertia_start=float(pso["inertia_start"]),
            inertia_end=float(pso["inertia_end"]),
            cognitive_coefficient=float(pso["cognitive_coefficient"]),
            social_coefficient=float(pso["social_coefficient"]),
            mutation_probability=float(pso["mutation_probability"]),
            velocity_limit=float(pso["velocity_limit"]),
            stagnation_iterations=int(pso["stagnation_iterations"]),
            seed=int(pso["seed"]),
        ),

        # 编队需求映射
        formations=formation_requirements,
    )

    # =====================================================================
    # 步骤 15：组装并返回完整项目配置
    # =====================================================================
    return ProjectConfiguration(
        simulation=simulation,
        allocation=allocation,
        allocator=allocator,
        output_path=str(runtime["output"]),
        seed=seed,
    )
