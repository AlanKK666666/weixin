"""
闭环仿真模块 -- ClosedLoopSimulation
=====================================

本模块是整个无人机任务分配系统的**闭环仿真核心**，负责将所有子系统串联起来进行端到端仿真运行。

在真实作战场景中，敌方行为是不断演变的（机动、欺骗、撤退等），我方需要持续
观测、识别、分配、执行，形成一个完整的感知-决策-执行闭环。本模块正是模拟这一
完整的 OODA（Observe-Orient-Decide-Act）循环：

    ┌───────────────────────────────────────────────────────────┐
    │                      闭环仿真架构                           │
    │                                                             │
    │   真实世界（敌方）          我方系统                           │
    │   ┌──────────────┐        ┌──────────────────────┐         │
    │   │ EnemyGroup    │        │ _observe_groups()    │         │
    │   │ Truth (真实)   │──噪声──▶│   观测 + 丢包         │         │
    │   │              │        │                      │         │
    │   │ _step_enemy_ │        │ IntentRecognizer    │         │
    │   │ groups()     │        │   意图识别 (Orient)   │         │
    │   │  行为样式驱动  │        │         │            │         │
    │   └──────────────┘        │         ▼            │         │
    │                           │ DynamicAllocation   │         │
    │                           │   Engine (Decide)   │         │
    │                           │         │            │         │
    │                           │         ▼            │         │
    │                           │ SimpleTaskController │         │
    │                           │   执行控制 (Act)      │         │
    │                           │         │            │         │
    │                           │         ▼            │         │
    │                           │ _evaluate_task_     │         │
    │                           │ effects()           │         │
    │                           │   效果评估 (反馈)     │         │
    │                           └──────────────────────┘         │
    └───────────────────────────────────────────────────────────┘

核心职责：
1. **场景生成**：创建敌方编组、分配意图与行为样式
2. **敌方运动仿真**：16 种行为样式驱动敌群机动，包括打击、侦察、诱饵、阻滞四类
3. **观测模拟**：加入位置/速度噪声和随机丢包，模拟真实传感器的不确定性
4. **我的投放仿真**：通过 SimpleTaskController 计算我方无人机控制指令
5. **效果评估**：判断打击/围捕是否满足完成条件
6. **终止判定**：保护区被突破（失败）或所有敌群被处理（成功）
7. **帧记录**：周期性记录仿真状态，供可视化模块使用

使用入口：`main()` 函数，或直接实例化 `ClosedLoopSimulation` 并调用 `run()`。
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass, field, replace
from enum import Enum
from math import cos, pi, sin

from .config import AllocationConfig
from .controllers import ROLE_ANGLES, SimpleTaskController
from .engine import DynamicAllocationEngine
from .geometry import add, distance, dot, limit, norm, normalize, perpendicular, scale, subtract
from .intent_recognition import OnlineIntentRecognizer
from .models import (
    AllocationPlan,
    DroneState,
    EnemyGroup,
    ExecutionFeedback,
    FeedbackOutcome,
    Intent,
    ResponseMode,
    TaskStatus,
    Vector2,
)


class EnemyBehaviorStyle(str, Enum):
    """
    敌方行为样式枚举 -- 16 种战术机动模式

    每种行为样式对应敌方编组在特定意图下的具体运动策略。
    行为样式按意图分为四大类，每类 4 种样式，共 16 种。
    """

    # ==================== 打击类 (STRIKE) ====================
    # 打击意图的敌方编组目标是突破我方防线，接近并攻击保护区。
    # 这四种样式代表不同的突防战术。

    DIRECT_ASSAULT = "direct_assault"
    # 直线强突：以最快速度直线冲向保护区。
    # 战术含义：最简单的突击方式，不进行规避机动，依赖速度压制防守方。
    # 速度特征：径向速度高(21.0)、切向波动小(2.0)，轨迹近似直线。
    # 威胁等级：最高 -- 接近速度最快，拦截窗口最小。

    WEAVING_ASSAULT = "weaving_asault"
    # 蛇形突防：沿主进攻方向做蛇形机动（正弦波摆动）。
    # 战术含义：通过周期性横向摆动增加命中难度，躲避拦截火力，
    #   同时保持整体前进方向。常见于突破防空火力网的战斗机战术。
    # 速度特征：径向速度较高(19.0)、切向振幅大(9.0*正弦波)，轨迹呈S形。

    FLANKING_ASSAULT = "flanking_assault"
    # 侧翼切入：从外层大半径弧线迂回，然后急转向保护区。
    # 战术含义：先通过大半径绕行避开正面防线，到达侧翼位置后
    #   突然转向加速突击。类似于篮球中的"走后门"战术。
    # 速度特征：外层以切向运动为主(径向12.0/切向15.0)，
    #   突破阈值后大幅增加径向速度(24.0)。

    LOITER_THEN_DASH = "loiter_then_dash"
    # 盘旋后突击：先在远距离盘旋待机（类似于空中加油区），到达触发时间后
    #   突然加速冲刺。
    # 战术含义：模仿无人机在安全距离游荡等待攻击窗口，时机成熟后
    #   发起突然袭击，使防守方难以预判攻击时机。
    # 速度特征：待机阶段以切向盘旋为主(切向13.0)，冲刺阶段径向速度达25.0。

    # ==================== 侦察类 (RECONNAISSANCE) ====================
    # 侦察意图的敌方编组目标是收集情报，在警戒区游走但不一定进攻。
    # 这四种样式代表不同的侦察搜索模式。

    ORBIT_SCAN = "orbit_scan"
    # 环绕侦察：在警戒区外围以环形轨迹绕飞，到达离开时间后撤出。
    # 战术含义：类似于卫星环绕目标进行持续监视，在一定距离保持
    #   等半径轨道，收集信号情报(SIGINT)和图像情报(IMINT)。
    # 速度特征：以切向运动为主(14.0)，径向做小幅度校正保持轨道半径。

    RACETRACK_PATROL = "racetrack_patrol"
    # 跑道式巡察：沿类椭圆形"跑道"轨迹往复巡逻，径向距离周期性变化。
    # 战术含义：类似于机场跑道形状的巡逻航线，在逼近-撤离之间循环，
    #   比固定圆轨道覆盖更大的径向范围，适合搜索宽度较大的区域。
    # 速度特征：切向速度稳定(15.0)，目标径向距离按正弦波变化(0.09频率)。

    SECTOR_SWEEP = "sector_sweep"
    # 扇区往返扫描：在固定扇区内做往返式扫描运动，每16秒切换方向。
    # 战术含义：类似于雷达的水平扇区扫描模式，在指定角度范围内
    #   来回扫掠，确保对扇区内目标的连续覆盖。
    # 速度特征：切向速度较高(16.0)，每16秒反转方向一次。

    CAUTIOUS_PROBE = "cautious_probe"
    # 谨慎抵近探测：周期性进-退循环（44秒周期），前24秒逼近、后20秒后退。
    # 战术含义：模拟谨慎的侦察行为，试探性接近观察目标反应后后退，
    #   如果发现防守薄弱则可能转入进攻，否则撤退。体现了"打了就跑"的
    #   侦察理念。
    # 速度特征：逼近阶段低速前进(径向11.0)，后退阶段低速撤离(径向10.0)。

    # ==================== 诱饵类 (DECOY) ====================
    # 诱饵意图的敌方编组目标是吸引和分散我方防守力量，
    # 为主要进攻力量创造突破机会。

    FEINT_RETREAT = "feint_retreat"
    # 单次佯攻撤退：先假装进攻（逼近），到达触发时间或阈值半径后突然掉头撤退。
    # 战术含义：经典的佯攻战术 -- 做出进攻姿态吸引防守方资源部署，
    #   然后在防守方投入大量兵力后迅速撤退，让防守方资源被浪费
    #   在错误的方向上。
    # 速度特征：逼近阶段径向速度19.0（看起来像真实进攻），撤退阶段径向速度21.0（快速脱离）。

    REPEATED_PROBE = "repeated_probe"
    # 反复试探：以34秒为周期反复逼近-撤退，达到总时间上限后永久脱离。
    # 战术含义：通过多次试探性进攻消耗防守方精力，类似于拳击中的
    #   刺拳(jab) -- 频繁骚扰但不全力出击，使对手疲于应对。
    # 速度特征：逼近阶段19.0径向速度，撤退阶段15.0径向速度。

    CROSSING_LURE = "crossing_lure"
    # 横向诱导：以大幅切向运动为主、辅以轻微径向逼近，到达触发时间后撤出。
    # 战术含义：通过在防线前方横向移动吸引注意力，可能诱导防守方
    #   无人机偏离最佳防守位置，为其他方向的进攻打开缺口。
    # 速度特征：切向速度大(17.0)，径向做小幅轨道校正，整体呈横向漂移。

    LATE_BREAK = "late_break"
    # 深度逼近后急转：先深入逼近（几乎到达保护区附近），在最后一刻急转弯撤离。
    # 战术含义：最具欺骗性的诱饵战术 -- 极限逼近后突然转向，可以
    #   触发防守方最高级别的警报和资源投入，撤离后留下防守真空。
    #   类似于棒球中的虚晃盗垒。
    # 速度特征：逼近阶段径向20.0（高速深入），撤离阶段径向23.0+切向13.0（剧烈转向）。

    # ==================== 阻滞类 (BLOCKING) ====================
    # 阻滞意图的敌方编组目标是在特定区域形成阻滞屏障，
    # 阻止我方无人机到达其他方向的敌群，或者掩护主力行动。

    CIRCULAR_BLOCKADE = "circular_blockade"
    # 环形阻滞：在固定半径上绕圈巡航，形成圆环形屏障。
    # 战术含义：在保护区外一定距离形成环形巡逻线，如果防守方无人机
    #   试图穿越去处理其他敌群，会遭遇这片区域的阻滞力量。
    # 速度特征：切向速度15.0（稳定的环形巡航），径向做小幅位置校正。

    SHUTTLE_SCREEN = "shuttle_screen"
    # 往返屏障：在固定半径附近做穿梭式往返运动，每14秒切换方向。
    # 战术含义：形成垂直于径向的"扫帚"式屏障，通过快速横向移动
    #   覆盖更大范围，阻止防守方在某个扇区集结。
    # 速度特征：切向速度17.0（快速穿梭），每14秒反转方向。

    INTERCEPT_SCREEN = "intercept_screen"
    # 迎击式掩护：在外层主动向内推进，到达阈值半径后转为切向巡逻。
    # 战术含义：从外层主动迎向防守方，迫使防守方优先处理这支力量，
    #   从而掩护其他方向的敌群。类似于后卫球员主动前压吸引防守。
    # 速度特征：外层径向14.0+切向7.0（主动迎击），内层切向18.0+小幅径向振荡。

    SPIRAL_BLOCKADE = "spiral_blockade"
    # 螺旋压迫：沿螺旋线缓慢向内逼近，径向距离按正弦波缓慢变化。
    # 战术含义：通过螺旋运动逐渐压缩防守空间，使防守方持续受到
    #   压力而无法从容调度资源，类似于蟒蛇的绞杀策略。
    # 速度特征：切向速度14.0，目标径向距离以极低频率(0.07)缓慢正弦变化。


# 行为样式库：每种意图下可用的行为样式集合
# 打击意图 -> 突防类样式；侦察意图 -> 侦察类样式；
# 诱饵意图 -> 欺骗类样式；阻滞意图 -> 屏障类样式
BEHAVIOR_LIBRARY: dict[Intent, tuple[EnemyBehaviorStyle, ...]] = {
    Intent.STRIKE: (
        EnemyBehaviorStyle.DIRECT_ASSAULT,
        EnemyBehaviorStyle.WEAVING_ASSAULT,
        EnemyBehaviorStyle.FLANKING_ASSAULT,
        EnemyBehaviorStyle.LOITER_THEN_DASH,
    ),
    Intent.RECONNAISSANCE: (
        EnemyBehaviorStyle.ORBIT_SCAN,
        EnemyBehaviorStyle.RACETRACK_PATROL,
        EnemyBehaviorStyle.SECTOR_SWEEP,
        EnemyBehaviorStyle.CAUTIOUS_PROBE,
    ),
    Intent.DECOY: (
        EnemyBehaviorStyle.FEINT_RETREAT,
        EnemyBehaviorStyle.REPEATED_PROBE,
        EnemyBehaviorStyle.CROSSING_LURE,
        EnemyBehaviorStyle.LATE_BREAK,
    ),
    Intent.BLOCKING: (
        EnemyBehaviorStyle.CIRCULAR_BLOCKADE,
        EnemyBehaviorStyle.SHUTTLE_SCREEN,
        EnemyBehaviorStyle.INTERCEPT_SCREEN,
        EnemyBehaviorStyle.SPIRAL_BLOCKADE,
    ),
}

# 行为样式的中文标签映射，用于事件日志和可视化的中文显示
BEHAVIOR_LABELS: dict[EnemyBehaviorStyle, str] = {
    EnemyBehaviorStyle.DIRECT_ASSAULT: "直线强突",
    EnemyBehaviorStyle.WEAVING_ASSAULT: "蛇形突防",
    EnemyBehaviorStyle.FLANKING_ASSAULT: "侧翼切入",
    EnemyBehaviorStyle.LOITER_THEN_DASH: "盘旋后突击",
    EnemyBehaviorStyle.ORBIT_SCAN: "环绕侦察",
    EnemyBehaviorStyle.RACETRACK_PATROL: "跑道式巡察",
    EnemyBehaviorStyle.SECTOR_SWEEP: "扇区往返扫描",
    EnemyBehaviorStyle.CAUTIOUS_PROBE: "谨慎抵近探测",
    EnemyBehaviorStyle.FEINT_RETREAT: "单次佯攻撤退",
    EnemyBehaviorStyle.REPEATED_PROBE: "反复试探",
    EnemyBehaviorStyle.CROSSING_LURE: "横向诱导",
    EnemyBehaviorStyle.LATE_BREAK: "深度逼近后急转",
    EnemyBehaviorStyle.CIRCULAR_BLOCKADE: "环形阻滞",
    EnemyBehaviorStyle.SHUTTLE_SCREEN: "往返屏障",
    EnemyBehaviorStyle.INTERCEPT_SCREEN: "迎击式掩护",
    EnemyBehaviorStyle.SPIRAL_BLOCKADE: "螺旋压迫",
}


@dataclass
class ClosedLoopConfig:
    """
    闭环仿真配置参数

    所有参数均包含物理/战术含义，控制仿真的时空尺度、运动学约束、
    观测不确定性、以及任务完成的判定门限。

    设计原则：参数之间存在内在物理约束关系（如 warning_radius 必须大于
    protected_radius），通过 __post_init__ 进行完整性验证。
    """

    # ---------------- 时间控制 ----------------

    dt: float = 0.5
    # 仿真时间步长（秒）。
    # 物理含义：每一步推进的时间增量。0.5 秒意味着每秒更新 2 帧。
    # 取值考量：足够小以保证运动学积分的精度（欧拉法），同时保证计算效率。

    max_time: float = 180.0
    # 最大仿真时间（秒）。
    # 战术含义：如果到达此时间仍未分出胜负，则以时间耗尽终止。
    # 典型场景：3 分钟（180秒）的近距离防空作战时间窗口。

    render_interval: float = 1.5
    # 状态快照记录间隔（秒）。
    # 含义：每隔 N 秒记录一帧完整仿真状态，用于后期可视化和分析。
    # 注意：这不影响仿真物理精度（dt），只影响帧记录的密度。

    # ---------------- 观测模型（传感器不确定性）----------------

    observation_position_noise: float = 7.0
    # 位置观测噪声标准差（米）。
    # 物理含义：模拟雷达/光电传感器的测距/定位误差，
    #   使用零均值高斯噪声 N(0, 7.0²) 叠加到真实位置的两个维度上。
    # 战术含义：传感器精度有限，观测位置与真实位置之间存在随机误差。

    observation_velocity_noise: float = 1.2
    # 速度观测噪声标准差（米/秒）。
    # 物理含义：模拟多普勒雷达或目标跟踪滤波器的测速误差，
    #   使用零均值高斯噪声 N(0, 1.2²) 叠加到真实速度的两个维度上。
    # 战术含义：速度观测的误差直接影响意图识别的准确性。

    observation_dropout_probability: float = 0.02
    # 观测丢包概率。
    # 物理含义：模拟传感器瞬时丢失目标的情况（如电磁干扰、遮挡等），
    #   每帧有 2% 的概率返回上一帧的旧观测值而非新观测。
    # 战术含义：观测链路不可靠，系统需要有应对信息中断的鲁棒性。

    # ---------------- 我方运动学约束 ----------------

    friendly_max_speed: float = 36.0
    # 我方无人机最大速度（米/秒，约 130 km/h）。
    # 物理含义：无人机平台的飞行包线限制，控制器输出的期望速度不能超过此值。
    # 战术含义：决定了我方截击和追击的能力上限。

    friendly_max_acceleration: float = 10.0
    # 我方无人机最大加速度（米/秒²，约 1g）。
    # 物理含义：推进系统的推力限制，体现为速度变化率的硬约束。
    # 战术含义：影响转弯半径和急停能力，高加速度意味着更灵活的机动。

    # ---------------- 敌方运动学约束 ----------------

    enemy_speed_scale: float = 1.0
    # 敌方速度缩放因子（无量纲）。
    # 物理含义：对所有敌方期望速度的全局缩放倍数，用于调整仿真难度。
    #   1.0 = 正常速度；>1.0 = 加速（增加难度）；<1.0 = 减速（降低难度）。
    # 战术含义：模拟敌方推进系统的性能差异或战术速度选择。

    enemy_max_speed: float = 28.0
    # 敌方无人机最大速度（米/秒，约 101 km/h）。
    # 物理含义：敌方平台的飞行包线限制。
    # 战术含义：通常低于我方速度(36.0)，反映攻击型无人机的速度-载荷权衡。

    enemy_max_acceleration: float = 6.0
    # 敌方无人机最大加速度（米/秒²，约 0.6g）。
    # 物理含义：敌方推进系统的加速度限制。
    # 战术含义：低于我方(10.0)，我方在机动性上占优。

    # ---------------- 区域定义（三层环形防御）----------------

    max_warning_zone_dwell_time: float = 60.0
    # 警戒区最大停留时间（秒）。
    # 物理含义：敌方在警戒区（warning_radius 内）停留超过此时间，
    #   系统将自动升级响应级别（从跟踪升级为围捕或打击）。
    # 战术含义：防止敌方在警戒区长期逗留而不受到有效处置。

    protected_radius: float = 100.0
    # 保护区半径（米）。
    # 物理含义：以保护中心为圆心的核心禁入区域半径。
    # 战术含义：任何敌方无人机进入此区域即视为"防线被突破"，仿真以失败终止。
    #   这代表我方必须死守的最后防线（如重要设施、指挥中心等）。

    warning_radius: float = 1000.0
    # 警戒区半径（米）。
    # 物理含义：以保护中心为圆心的警戒监视区域半径。
    # 战术含义：敌方进入此区域后开始被系统关注和跟踪，触发意图识别和
    #   任务分配。这是防御响应的触发线。

    departure_radius: float = 1250.0
    # 撤离圈半径（米）。
    # 物理含义：敌方离开此半径且向外运动时，视为"已撤离"，从活动列表中移除。
    # 战术含义：超出此范围的敌方不再构成威胁，回收分配给它的我方方面资源。
    #   必须大于 warning_radius，确保只有真正远离的敌方才被标记为撤离。

    # ---------------- 打击效果判定参数 ----------------

    strike_effect_radius: float = 200.0
    # 打击效果半径（米）。
    # 物理含义：我方无人机与敌群质心距离小于此值时，计入"有效打击位置"。
    # 战术含义：对应武器的有效射程或电子干扰的有效范围。

    strike_dwell_time: float = 6.0
    # 打击驻留时间（秒）。
    # 物理含义：在数量对等(1:1)条件下，需要持续满足打击条件的最小时间。
    # 战术含义：武器系统需要一定时间锁定目标并完成杀伤链(fire control loop)。

    strike_min_dwell_time: float = 1.5
    # 最小打击驻留时间（秒）。
    # 物理含义：无论兵力优势多大，打击至少需要持续此时间才能完成。
    # 战术含义：即使有压倒性数量优势，杀伤链有最短完成时间。

    strike_advantage_exponent: float = 1.2
    # 打击优势指数（无量纲）。
    # 物理含义：兵力比例对完成时间的加速效果指数。
    #   公式：完成时间 = max(min_dwell_time, dwell_time / (ratio^exponent))
    #   其中 ratio = friendly_count / enemy_count
    #   指数 > 1 意味着数量优势的边际收益递减。
    # 战术含义：多对一打击时效率更高，但不是线性加速（考虑协调成本）。

    strike_intercept_radius_ratio: float = 0.35
    # 截击半径比例（无量纲，0~1之间）。
    # 物理含义：决定截击点位于保护区-警戒区之间的位置比例。
    #   截击半径 = protected_radius + ratio * (warning_radius - protected_radius)
    #   0.35 意味着截击点位于从保护区边界向警戒区推进 35% 的位置。
    # 战术含义：截击点越靠外（ratio越大），拦截越早但越耗能；
    #   越靠内则越危险但留有更多机动空间。

    # ---------------- 围捕效果判定参数 ----------------

    capture_slot_tolerance: float = 65.0
    # 围捕槽位容差（米）。
    # 物理含义：我方无人机到达其分配的围捕槽位（以敌群为圆心的指定角度位置）
    #   时，距离容差。小于此距离即认为"就位"。
    # 战术含义：围捕编队不需要精确到达理论位置，允许一定的空间误差。

    capture_dwell_time: float = 3.0
    # 围捕驻留时间（秒）。
    # 物理含义：围捕编队所有成员到达指定槽位后，需要持续保持的时间。
    # 战术含义：形成有效包围圈需要一定时间来切断敌方逃逸路径。

    # ---------------- 场景生成参数 ----------------

    enemy_count: int = 8
    # 敌方无人机总数。
    # 物理含义：敌方投入的总兵力。每架敌机都属于某个编组。

    friendly_count: int = 8
    # 我方无人机总数。
    # 物理含义：我方可用于防御的无人机总数。
    # 战术含义：1:1 兵力对比的对称场景。

    enemy_initial_radius_min: float = 1260.0
    enemy_initial_radius_max: float = 1420.0
    # 敌方初始距离范围（米）。
    # 物理含义：敌群生成时距离保护中心的径向距离在 [min, max] 之间随机分布。
    # 战术含义：敌方从预警区域外（>warning_radius=1000m）出现，给予我方
    #   一定的预警时间。

    enemy_initial_angular_jitter: float = 0.18
    # 敌方初始角度抖动（弧度，约10.3度）。
    # 物理含义：敌群在圆周方向上的随机偏移量，避免所有敌群精确均匀分布。
    # 战术含义：增加场景的随机性，避免过于理想的对称配置。

    enemy_initial_formation_radius: float = 32.0
    # 敌方编队半径（米）。
    # 物理含义：编组内各成员围绕编组质心分布的圆形半径。
    # 战术含义：同组无人机在空间上聚集但有一定分散度，避免"扎堆"。

    # ---------------- 随机控制 ----------------

    seed: int = 7
    # 随机数种子。
    # 物理含义：用于初始化伪随机数生成器，保证仿真结果可复现。
    # 战术含义：同一 seed 产生完全相同的场景和随机事件序列，
    #   便于对比不同算法的效果。

    enemy_group_count: int | None = None
    # 敌方编组数量（可选）。
    # 物理含义：如果指定，则按此数量生成编组；否则自动在合理范围内随机选择。
    # 约束：每个编组 2~5 架无人机，总数为 enemy_count。

    # ---------------- 行为样式控制 ----------------

    behavior_library: str = "rich"
    # 行为样式库选择："basic" 或 "rich"。
    # "basic"：每种意图只使用第一种样式（最简单的行为）。
    # "rich"：每种意图随机选择一种样式（多样化行为）。
    # 战术含义：控制敌方行为的复杂度，用于消融实验。

    forced_behavior_by_intent: dict[str, str] = field(default_factory=dict)
    # 按意图强制指定行为样式。
    # 例如：{"strike": "weaving_assault"} 强制所有打击意图的编组使用蛇形突防。
    # 战术含义：用于测试系统对特定敌方战术的响应能力。

    forced_behavior_styles: tuple[str, ...] = ()
    # 按编组序号强制指定行为样式。
    # 例如：("direct_assault", "orbit_scan") 强制第1组为直线强突、第2组为环绕侦察。
    # 超出此序列的编组按默认逻辑选择。
    # 战术含义：用于构造精确的测试场景。

    def __post_init__(self) -> None:
        """参数验证 -- 确保所有参数满足物理约束和逻辑一致性"""
        if self.friendly_count <= 0:
            raise ValueError("friendly_count must be positive")
        if self.enemy_count < 2:
            raise ValueError(
                "enemy_count must be at least 2 because each enemy group "
                "requires at least 2 drones"
            )
        if self.friendly_max_speed <= 0 or self.enemy_max_speed <= 0:
            raise ValueError("friendly and enemy maximum speeds must be positive")
        if self.friendly_max_acceleration <= 0 or self.enemy_max_acceleration <= 0:
            raise ValueError("friendly and enemy accelerations must be positive")
        if self.enemy_speed_scale <= 0:
            raise ValueError("enemy_speed_scale must be positive")
        if self.strike_dwell_time <= 0 or self.strike_min_dwell_time <= 0:
            raise ValueError("strike dwell times must be positive")
        if self.strike_min_dwell_time > self.strike_dwell_time:
            raise ValueError(
                "strike_min_dwell_time cannot exceed strike_dwell_time"
            )
        if self.strike_advantage_exponent <= 0:
            raise ValueError("strike_advantage_exponent must be positive")
        if not 0.0 < self.strike_intercept_radius_ratio < 1.0:
            raise ValueError("strike_intercept_radius_ratio must be in (0, 1)")
        if self.max_warning_zone_dwell_time <= 0:
            raise ValueError("max_warning_zone_dwell_time must be positive")
        if self.protected_radius <= 0:
            raise ValueError("protected_radius must be positive")
        # 三层环形防御的嵌套约束：保护层 ⊂ 警戒层 ⊂ 撤离层
        if self.warning_radius <= self.protected_radius:
            raise ValueError("warning_radius must exceed protected_radius")
        if self.departure_radius <= self.warning_radius:
            raise ValueError("departure_radius must exceed warning_radius")
        if self.enemy_initial_formation_radius < 0:
            raise ValueError("enemy_initial_formation_radius cannot be negative")
        # 确保初始位置在警戒区之外（减去编队半径避免编队成员进入警戒区）
        if (
            self.enemy_initial_radius_min - self.enemy_initial_formation_radius
            <= self.warning_radius
        ):
            raise ValueError(
                "enemy initial positions must be outside the warning radius"
            )
        if self.enemy_initial_radius_max < self.enemy_initial_radius_min:
            raise ValueError(
                "enemy_initial_radius_max must be at least "
                "enemy_initial_radius_min"
            )
        if not 0 <= self.enemy_initial_angular_jitter <= pi:
            raise ValueError(
                "enemy_initial_angular_jitter must be between 0 and pi"
            )
        # 编组数量与总数的约束：每组 2~5 架
        if self.enemy_group_count is not None:
            minimum_required = 2 * self.enemy_group_count
            maximum_capacity = 5 * self.enemy_group_count
            if not minimum_required <= self.enemy_count <= maximum_capacity:
                raise ValueError(
                    "enemy_group_count is incompatible with enemy_count: "
                    "each enemy group must contain between 2 and 5 drones"
                )
        if self.behavior_library not in {"basic", "rich"}:
            raise ValueError('behavior_library must be either "basic" or "rich"')
        # 验证强制指定的行为样式是否为已知样式
        known_styles = {style.value for styles in BEHAVIOR_LIBRARY.values() for style in styles}
        unknown = set(self.forced_behavior_styles) - known_styles
        if unknown:
            raise ValueError(f"Unknown enemy behavior styles: {sorted(unknown)}")
        known_intents = {intent.value for intent in Intent}
        unknown_intents = set(self.forced_behavior_by_intent) - known_intents
        if unknown_intents:
            raise ValueError(f"Unknown enemy intentions: {sorted(unknown_intents)}")
        # 验证强制样式是否与该意图兼容
        for intent_name, style_name in self.forced_behavior_by_intent.items():
            style = EnemyBehaviorStyle(style_name)
            intent = Intent(intent_name)
            if style not in BEHAVIOR_LIBRARY[intent]:
                raise ValueError(f"{style_name} is incompatible with {intent_name}")


@dataclass
class EnemyMember:
    """敌方个体无人机状态（地面真值）

    每个 EnemyMember 属于一个 EnemyGroupTruth，是编组中的独立单元。
    成员级别的运动通过编组质心运动叠加相对偏移来更新。
    """
    member_id: str            # 成员唯一标识，如 "E-1"
    group_id: str             # 所属编组标识
    position: Vector2         # 真实位置（无噪声）
    velocity: Vector2         # 真实速度（无噪声）
    active: bool = True       # 是否仍活跃（未消灭、未撤离）


@dataclass
class EnemyGroupTruth:
    """敌方编组地面真值（Ground Truth）

    存储每个敌群的完整真实状态，包括意图、行为样式、机动参数等。
    这是仿真中的"上帝视角"数据，我方面通过带噪声的观测来感知。
    """
    group_id: str                       # 编组标识，如 "RED-1"
    intent: Intent                      # 真实战术意图
    behavior_style: EnemyBehaviorStyle  # 当前行为样式
    member_ids: list[str]               # 编组成员的 ID 列表
    position: Vector2                   # 编组质心真实位置
    velocity: Vector2                   # 编组质心真实速度
    phase: float                        # 运动相位（用于正弦波等周期性运动中制造差异）
    turn_direction: float               # 转向方向（+1.0 或 -1.0，控制切向运动方向）
    trigger_time: float                 # 触发时间（LOITER_THEN_DASH 等样式的时间切换点）
    maneuver_scale: float               # 机动强度缩放因子（0.85~1.15，制造个体差异）
    active: bool = True                 # 是否仍活跃
    neutralized: bool = False           # 是否已被打击消灭
    controlled: bool = False            # 是否已被围捕控制
    escaped: bool = False               # 是否已撤出撤离圈

    @property
    def safe(self) -> bool:
        """编组是否已"安全"（不再构成威胁）

        三种安全状态：
        - neutralized: 被打击消灭
        - controlled: 被围捕控制
        - escaped: 主动撤离
        """
        return self.neutralized or self.controlled or self.escaped


# ---------------- 帧记录数据结构 ----------------
# 以下 dataclass 用于记录每一帧仿真的快照状态，
# 供可视化模块和分析工具使用。均为 frozen（不可变）以保护数据完整性。

@dataclass(frozen=True)
class FriendlyFrameState:
    """单帧中我方一架无人机的状态快照"""
    drone_id: str              # 无人机标识
    position: Vector2          # 当前真实位置
    velocity: Vector2          # 当前真实速度
    task_id: str | None        # 当前执行的任务 ID
    role: str | None           # 在编队中的角色（如 "leader", "wing_1" 等）
    mode: ResponseMode | None  # 响应模式（打击/围捕/跟踪）
    target_group_id: str | None # 目标敌群 ID


@dataclass(frozen=True)
class EnemyFrameState:
    """单帧中敌方一架无人机的状态快照"""
    member_id: str     # 成员标识
    group_id: str      # 所属编组
    position: Vector2  # 真实位置
    velocity: Vector2  # 真实速度
    active: bool       # 是否活跃


@dataclass(frozen=True)
class GroupFrameState:
    """单帧中一个敌群组的状态快照（含观测信息）"""
    group_id: str                       # 编组标识
    true_intent: Intent                 # 真实意图（用于事后分析）
    behavior_style: EnemyBehaviorStyle  # 真实行为样式（用于事后分析）
    estimated_position: Vector2         # 系统估计的位置（带噪声）
    estimated_velocity: Vector2         # 系统估计的速度（带噪声）
    belief: dict[Intent, float]         # 意图置信度分布（意图识别器输出）
    warning_dwell_time: float           # 在警戒区的累计停留时间
    escalation_mode: ResponseMode | None # 升级后的响应模式
    active: bool                        # 是否活跃
    outcome: str                        # 结果标签："active"/"neutralized"/"controlled"/"departed"


@dataclass(frozen=True)
class TaskFrameState:
    """单帧中一个任务的状态快照"""
    task_id: str                      # 任务标识
    group_id: str                     # 目标敌群
    mode: ResponseMode                # 响应模式
    status: TaskStatus                # 任务状态
    assigned_drone_ids: tuple[str, ...] # 分配的无人机 ID 列表
    minimum_agents: int               # 最低所需无人机数


@dataclass(frozen=True)
class SimulationFrame:
    """一帧完整的仿真快照

    包含某一时刻所有实体的状态，是仿真输出和可视化的基本数据单元。
    """
    time: float                                    # 仿真时间
    protected_radius: float                        # 保护区半径（用于绘制同心圆）
    warning_radius: float                          # 警戒区半径
    departure_radius: float                        # 撤离圈半径
    max_warning_zone_dwell_time: float             # 警戒区最大停留时间
    friendly: tuple[FriendlyFrameState, ...]       # 所有我方无人机状态
    enemy: tuple[EnemyFrameState, ...]             # 所有敌方无人机状态
    groups: tuple[GroupFrameState, ...]            # 所有敌群状态
    tasks: tuple[TaskFrameState, ...]              # 所有活跃任务状态
    event: str                                     # 当前帧对应的事件描述


@dataclass
class SimulationResult:
    """仿真运行结果

    包含仿真完成后的完整数据，供分析和可视化使用。
    """
    success: bool                               # 任务是否成功（所有敌群被处理）
    reason: str                                 # 终止原因（如 "all_enemy_groups_safe"）
    duration: float                             # 仿真持续时间
    frames: list[SimulationFrame]               # 所有帧快照
    hidden_intents: dict[str, Intent]            # 敌方真实意图（事后揭露）
    hidden_behaviors: dict[str, EnemyBehaviorStyle] # 敌方真实行为样式（事后揭露）
    metrics: dict[str, float | int]             # 仿真统计指标
    events: list[str] = field(default_factory=list)  # 事件日志


class ClosedLoopSimulation:
    """
    闭环仿真主类

    将场景生成、敌方运动、观测模拟、意图识别、任务分配、执行控制、
    效果评估等模块串联为一个完整的闭环仿真循环。

    使用方式：
        sim = ClosedLoopSimulation(ClosedLoopConfig(seed=42))
        result = sim.run()
        # result 包含所有帧数据、指标和事件日志

    主要状态变量：
    - truth_groups: 敌方编组的地面真值（上帝视角）
    - enemy_members: 敌方个体成员的地面真值
    - latest_estimates: 最新观测估计（我方视角，带噪声）
    - latest_plan: 最新分配方案
    - effect_dwell: 各任务的持续满足条件时间（用于判定完成）

    Attributes:
        config: 仿真配置参数
        engine: 动态分配引擎
        controller: 简单任务控制器
        recognizer: 在线意图识别器
    """

    def __init__(
        self,
        config: ClosedLoopConfig | None = None,
        allocator: str = "greedy",
        allocation_config: AllocationConfig | None = None,
    ) -> None:
        """
        初始化闭环仿真

        步骤：
        1. 创建配置并验证一致性
        2. 创建我方无人机编队
        3. 初始化 DynamicAllocationEngine（决策引擎）
        4. 初始化 SimpleTaskController（执行控制器）
        5. 初始化 OnlineIntentRecognizer（意图识别器）
        6. 生成敌方编组场景

        Args:
            config: 闭环仿真配置
            allocator: 分配器类型 ("greedy", "exact", "pso")
            allocation_config: 分配引擎的独立配置
        """
        self.config = config or ClosedLoopConfig()
        self.random = random.Random(self.config.seed)

        # 如果未提供分配配置，自动从闭环配置派生默认值
        if allocation_config is None:
            allocation_config = AllocationConfig(
                protected_radius=self.config.protected_radius,
                warning_radius=self.config.warning_radius,
                departure_radius=self.config.departure_radius,
                max_warning_zone_dwell_time=(
                    self.config.max_warning_zone_dwell_time
                ),
                replanning_period=3.0,      # 每3秒重新规划
                minimum_dwell_time=4.0,      # 最小任务持续时间
                emergency_time_to_protected_area=28.0,  # 紧急拦截时间窗
            )
            # 连续执行模式：先到达的无人机不等后续队友
            # 关闭编队同步窗口，允许各机独立行动
            for mode in (ResponseMode.STRIKE, ResponseMode.CAPTURE):
                allocation_config.formations[mode] = replace(
                    allocation_config.formations[mode],
                    synchronization_window=None,
                )
        elif (
            allocation_config.protected_radius != self.config.protected_radius
            or allocation_config.warning_radius != self.config.warning_radius
            or allocation_config.departure_radius != self.config.departure_radius
            or allocation_config.max_warning_zone_dwell_time
            != self.config.max_warning_zone_dwell_time
        ):
            raise ValueError(
                "Simulation and allocation zone/dwell settings must match"
            )

        # 初始化各子系统
        self.engine = DynamicAllocationEngine(
            self._create_friendly_drones(),
            config=allocation_config,
            allocator=allocator,
        )
        self.controller = SimpleTaskController(
            max_speed=self.config.friendly_max_speed,
            max_acceleration=self.config.friendly_max_acceleration,
            strike_effect_radius=self.config.strike_effect_radius,
            # 截击半径 = 保护区 + ratio * (警戒区 - 保护区)
            # 在此半径以内的敌方将被考虑截击
            strike_intercept_radius=(
                self.config.protected_radius
                + self.config.strike_intercept_radius_ratio
                * (
                    self.config.warning_radius
                    - self.config.protected_radius
                )
            ),
            protected_center=allocation_config.protected_center,
            station_count=self.config.friendly_count,
        )
        self.recognizer = OnlineIntentRecognizer(
            allocation_config.protected_center,
            allocation_config.protected_radius,
            allocation_config.warning_radius,
        )

        # 生成敌方场景（随机编组、意图、行为样式）
        self.truth_groups, self.enemy_members = self._create_enemy_scenario()

        # 运行时状态变量
        self.latest_estimates: dict[str, EnemyGroup] = {}   # 最新观测估计
        self.latest_plan: AllocationPlan | None = None      # 最新分配方案
        self.effect_dwell: dict[str, float] = {}  # 任务效果驻留时间 {task_id: seconds}
        self.events: list[str] = []               # 事件日志
        self.frames: list[SimulationFrame] = []   # 帧快照缓存
        self.reported_dwell_escalations: set[str] = set()  # 已报告的驻留升级（防重复）

        # 性能统计
        self.peak_friendly_speed = 0.0   # 我方峰值速度
        self.peak_enemy_speed = max(     # 敌方初始峰值速度
            (norm(group.velocity) for group in self.truth_groups.values()),
            default=0.0,
        )

    # ==================================================================
    #  主仿真循环
    # ==================================================================

    def run(self) -> SimulationResult:
        """
        执行完整的闭环仿真

        主循环流程（每个 dt 步长执行一次）：

        步骤1 - 初始观测：获取敌群的带噪声观测
        步骤2 - 初始规划：根据初始观测生成任务分配方案
        步骤3 - 主循环开始：
            a) 推进时间：now += dt
            b) 步进敌群运动：根据行为样式更新所有敌群的位置和速度
            c) 观测：获取新的带噪声观测 + 意图识别
            d) 实时分配更新：将新观测输入分配引擎，可能触发重规划
            e) 记录驻留升级事件
            f) 执行控制：根据分配方案计算我方无人机控制指令
            g) 效果评估：判断打击/围捕是否满足完成条件
            h) 同步结果：将分配引擎的结果同步到地面真值
            i) 撤离判定：检查是否有敌群离开撤离圈
            j) 终止检查：保护区是否被突破？所有敌群是否已处理？
            k) 帧记录：按 render_interval 周期记录快照

        终止条件：
        - 成功：所有敌群进入 safe 状态（消灭/围捕/撤离）
        - 失败：任一敌机进入保护区（protected_radius 内）
        - 超时：达到 max_time

        Returns:
            SimulationResult: 包含成功标志、终止原因、所有帧数据和统计指标
        """
        now = 0.0

        # ---- 步骤1：初始观测 ----
        estimates = self._observe_groups()

        # ---- 步骤2：初始规划 ----
        self.latest_plan = self.engine.update_groups(
            estimates,
            now,
            reason="simulation_start",
        )
        if self.latest_plan is None:
            self.latest_plan = self.engine.replan(now, "simulation_start")
        self.events.append(self._intent_summary())
        self._record_frame(now, "仿真开始")

        next_render = self.config.render_interval
        terminal_reason = "time_limit"
        success = False

        # ---- 步骤3：主循环 ----
        while now < self.config.max_time:
            # [a] 推进仿真时间
            now = round(now + self.config.dt, 10)

            # [b] 推进敌方运动 -- 所有活跃敌群按各自行为样式运动一个步长
            self._step_enemy_groups(now, self.config.dt)

            # [c] 观测 -- 对每个敌群进行带噪声观测 + 意图识别
            estimates = self._observe_groups()

            # [d] 实时分配更新 -- 新观测可能触发重规划
            plan = self.engine.update_groups(
                estimates,
                now,
                reason="dynamic_observation",
            )
            if plan is not None:
                self.latest_plan = plan

            # [e] 记录驻留升级事件 -- 敌群在警戒区停留过久，自动升级响应模式
            self._record_new_dwell_escalations(now)

            # [f] 执行控制 -- 根据分配方案，由控制器计算并施加控制指令
            self.controller.step(self.engine, self.config.dt, now)
            self.peak_friendly_speed = max(
                self.peak_friendly_speed,
                max(
                    (norm(drone.velocity) for drone in self.engine.drones.values()),
                    default=0.0,
                ),
            )

            # [g] 效果评估 -- 判断打击/围捕是否满足条件，满足则标记完成
            feedback_plan = self._evaluate_task_effects(now)
            if feedback_plan is not None:
                self.latest_plan = feedback_plan

            # [h] 同步结果 -- 将分配引擎中标记为已处理的结果同步到地面真值
            self._synchronize_truth_outcomes()

            # [i] 撤离判定 -- 检查是否有敌群离开撤离圈
            departure_changed = self._mark_safe_departures()
            if departure_changed:
                # 如有敌群撤离，重新观测并更新分配
                estimates = self._observe_groups()
                plan = self.engine.update_groups(
                    estimates,
                    now,
                    reason="enemy_departure",
                )
                if plan is not None:
                    self.latest_plan = plan

            # [j] 终止条件检查
            breached = self._breached_protected_area()  # 是否被突破？
            all_safe = all(group.safe for group in self.truth_groups.values())  # 是否全部处理？
            if breached:
                terminal_reason = "protected_area_breached"
                success = False
            elif all_safe:
                terminal_reason = "all_enemy_groups_safe"
                success = True

            # [k] 帧记录 -- 按固定间隔记录快照，或触发终止时立即记录最后一帧
            if now + 1e-9 >= next_render or breached or all_safe:
                event = self.events[-1] if self.events else "闭环运行"
                self._record_frame(now, event)
                next_render += self.config.render_interval

            if breached or all_safe:
                break

        # ---- 汇总统计指标 ----
        metrics = dict(self.engine.metrics_snapshot())
        metrics.update(
            {
                "simulation_duration": now,
                "friendly_drones": len(self.engine.drones),
                "enemy_drones": len(self.enemy_members),
                "enemy_groups": len(self.truth_groups),
                "neutralized_groups": sum(
                    group.neutralized for group in self.truth_groups.values()
                ),
                "controlled_groups": sum(
                    group.controlled for group in self.truth_groups.values()
                ),
                "departed_groups": sum(
                    group.escaped for group in self.truth_groups.values()
                ),
                "friendly_speed_limit": self.config.friendly_max_speed,
                "enemy_speed_limit": self.config.enemy_max_speed,
                "peak_friendly_speed": self.peak_friendly_speed,
                "peak_enemy_speed": self.peak_enemy_speed,
            }
        )

        return SimulationResult(
            success=success,
            reason=terminal_reason,
            duration=now,
            frames=self.frames,
            hidden_intents={
                group_id: group.intent
                for group_id, group in self.truth_groups.items()
            },
            hidden_behaviors={
                group_id: group.behavior_style
                for group_id, group in self.truth_groups.items()
            },
            metrics=metrics,
            events=list(self.events),
        )

    # ==================================================================
    #  场景生成
    # ==================================================================

    def _create_friendly_drones(self) -> list[DroneState]:
        """
        创建我方无人机编队

        无人机均匀分布在一个双层圆环上，奇数编号在内外圈交替排列，
        确保空间覆盖的均匀性。

        部署半径：120m（外层）和 135m（内层，交替）
        部署位置公式：position = (radius * cos(2π * i / N), radius * sin(2π * i / N))

        Returns:
            DroneState 列表，每架无人机有唯一 ID 和部署位置
        """
        drones: list[DroneState] = []
        for index in range(self.config.friendly_count):
            angle = 2.0 * pi * index / self.config.friendly_count
            # 内外圈交替分布，增加空间覆盖度
            radius = 120.0 + 15.0 * (index % 2)
            drones.append(
                DroneState(
                    drone_id=f"UAV-{index + 1}",
                    position=(radius * cos(angle), radius * sin(angle)),
                    effective_speed=self.config.friendly_max_speed,
                )
            )
        return drones

    def _create_enemy_scenario(
        self,
    ) -> tuple[dict[str, EnemyGroupTruth], dict[str, EnemyMember]]:
        """
        创建敌方编组场景 -- 包含编组分配算法

        编组分配算法详细说明：

        1. 确定编组数量（group_count）：
           - 如果配置中指定了 enemy_group_count，使用指定值
           - 否则在合理范围内随机选择：
             最小编组数 = ceil(enemy_count / 5)  （每组最多5架）
             最大编组数 = floor(enemy_count / 2)  （每组最少2架）

        2. 分配编组大小 -- _random_enemy_group_sizes(group_count)：
           将 enemy_count 架无人机随机划分到 group_count 个编组中，
           每个编组 2~5 架，且确保不是均匀分配（增加多样性）。

        3. 分配战术意图 -- 保证至少1个打击意图：
           算法核心约束：仿真场景中必须至少存在一组打击意图的敌群，
           否则可能缺乏足够的进攻压力。
           具体步骤：
           a) 第一个意图固定为 STRIKE（保证至少1个打击意图）
           b) 从剩余意图池 [RECONNAISSANCE, DECOY, BLOCKING] 中随机抽取
              并随机排列，填充到 group_count - 1 个组
           c) 如果编组数量超过可用意图数，从全部意图中随机抽取补充
           d) 最后将所有意图随机打乱，避免打击编组总是第1组

        4. 为每个编组设置运动参数：
           - behavior_style: 根据意图和行为样式库选择
           - position: 在 [min_radius, max_radius] 范围内的随机角度位置
           - velocity: 根据意图和样式计算初始速度方向
           - phase, turn_direction, trigger_time, maneuver_scale: 随机参数
                   用于制造编组之间的行为差异

        5. 生成编组成员 -- 每个成员在编组质心周围以圆形编队分布

        Returns:
            (truth_groups, enemy_members) 元组
        """
        # ---- 步骤1：确定编组数量 ----
        if self.config.enemy_group_count is not None:
            group_count = self.config.enemy_group_count
        else:
            # 自动计算合理范围：每组 2~5 架
            minimum_groups = (self.config.enemy_count + 4) // 5  # 向上取整 /5
            maximum_groups = self.config.enemy_count // 2        # 向下取整 /2
            group_count = self.random.randint(minimum_groups, maximum_groups)

        # ---- 步骤2：分配编组大小 ----
        sizes = self._random_enemy_group_sizes(group_count)

        # ---- 步骤3：分配战术意图（保证至少1个打击意图） ----
        # 核心：第一个意图固定为 STRIKE，确保至少有一组进攻力量
        intentions = [Intent.STRIKE]
        # 其余意图候选池
        remaining = [
            Intent.RECONNAISSANCE,
            Intent.DECOY,
            Intent.BLOCKING,
        ]
        self.random.shuffle(remaining)
        # 从候选池中填充剩余位置（n-1个，因为STRIKE已占用1个）
        intentions.extend(remaining[: group_count - 1])
        # 如果编组数超过可用意图数（group_count > 4），补充随机意图
        while len(intentions) < group_count:
            intentions.append(self.random.choice(list(Intent)))
        # 打乱意图顺序，使各组意图分布不可预测
        self.random.shuffle(intentions)

        # ---- 步骤4-5：为每个编组设置参数并生成成员 ----
        base_angle = self.random.uniform(-pi, pi)  # 随机基准角度
        groups: dict[str, EnemyGroupTruth] = {}
        members: dict[str, EnemyMember] = {}
        member_index = 1

        for group_index, (size, intent) in enumerate(zip(sizes, intentions), start=1):
            # 4a: 选择行为样式
            behavior_style = self._select_behavior_style(intent, group_index)

            # 4b: 计算编组初始位置（在警戒区外的圆环上随机分布）
            # 基准角度 + 均匀间隔 + 随机抖动
            angle = base_angle + 2.0 * pi * (group_index - 1) / group_count
            angle += self.random.uniform(
                -self.config.enemy_initial_angular_jitter,
                self.config.enemy_initial_angular_jitter,
            )
            # 随机径向距离
            radius = self.random.uniform(
                self.config.enemy_initial_radius_min,
                self.config.enemy_initial_radius_max,
            )
            position = (radius * cos(angle), radius * sin(angle))

            # 4c: 计算运动参数
            # inward: 指向保护中心的单位向量
            inward = normalize(scale(position, -1.0))
            # tangent: 垂直于 inward 的切向单位向量
            tangent = perpendicular(inward)
            turn_direction = self.random.choice((-1.0, 1.0))  # 随机选择转向方向
            trigger_time = self.random.uniform(38.0, 72.0)    # 行为切换时间（38~72秒）
            maneuver_scale = self.random.uniform(0.85, 1.15)  # 机动强度（0.85~1.15倍）

            # 4d: 计算初始速度（根据意图和样式确定速度的径向/切向分量）
            velocity = limit(
                scale(
                    self._initial_enemy_velocity(
                        intent,
                        behavior_style,
                        inward,
                        tangent,
                        turn_direction,
                        maneuver_scale,
                    ),
                    self.config.enemy_speed_scale,
                ),
                self.config.enemy_max_speed,
            )

            # 4e: 创建编组
            group_id = f"RED-{group_index}"
            member_ids = []
            group = EnemyGroupTruth(
                group_id=group_id,
                intent=intent,
                behavior_style=behavior_style,
                member_ids=member_ids,
                position=position,
                velocity=velocity,
                phase=self.random.uniform(0.0, 2.0 * pi),  # 随机初始相位
                turn_direction=turn_direction,
                trigger_time=trigger_time,
                maneuver_scale=maneuver_scale,
            )
            groups[group_id] = group

            # 5: 生成编组成员 -- 以编组质心为圆心、formation_radius 为半径均匀分布
            for local_index in range(size):
                member_id = f"E-{member_index}"
                member_index += 1
                member_ids.append(member_id)
                offset_angle = 2.0 * pi * local_index / size + group.phase
                formation_radius = self.config.enemy_initial_formation_radius
                offset = (
                    formation_radius * cos(offset_angle),
                    formation_radius * sin(offset_angle),
                )
                members[member_id] = EnemyMember(
                    member_id=member_id,
                    group_id=group_id,
                    position=add(position, offset),
                    velocity=velocity,
                )

        return groups, members

    def _random_enemy_group_sizes(self, group_count: int) -> list[int]:
        """
        将敌方机群随机划分为非均匀的编组

        约束：
        - 每个编组至少 2 架、最多 5 架
        - 所有编组大小之和 = enemy_count
        - 尽量避免均匀分配（相同大小），增加场景多样性

        算法：
        对每个编组依次确定大小，剩余数量按可调整范围约束随机分配。
        分配完成后检查是否为均匀分配，若是且存在其他可行分配则进行调整。

        Args:
            group_count: 编组数量

        Returns:
            各编组的大小列表
        """
        remaining = self.config.enemy_count
        sizes: list[int] = []
        for group_index in range(group_count):
            groups_left = group_count - group_index - 1
            # 最小：剩余组数 * 2（每组至少2架），最大：剩余组数 * 5（每组最多5架）
            minimum_size = max(2, remaining - 5 * groups_left)
            maximum_size = min(5, remaining - 2 * groups_left)
            size = self.random.randint(minimum_size, maximum_size)
            sizes.append(size)
            remaining -= size

        # 避免意外的均匀分配：如果所有编组大小相同且不是极值情况
        # （all=2 或 all=5 时均匀分配不可避免），则进行调整
        if (
            group_count > 1
            and len(set(sizes)) == 1
            and 2 * group_count < self.config.enemy_count < 5 * group_count
        ):
            # 找到一个大于2的编组作为"捐献者"
            donor = next(
                index for index, size in enumerate(sizes) if size > 2
            )
            # 找到一个小于5的编组作为"接收者"
            receiver = next(
                index
                for index, size in enumerate(sizes)
                if index != donor and size < 5
            )
            sizes[donor] -= 1
            sizes[receiver] += 1

        self.random.shuffle(sizes)
        return sizes

    def _select_behavior_style(
        self,
        intent: Intent,
        group_index: int,
    ) -> EnemyBehaviorStyle:
        """
        为指定意图的编组选择行为样式

        优先级：
        1. forced_behavior_by_intent：按意图强制指定（最高优先级）
        2. forced_behavior_styles：按编组序号指定（中优先级）
        3. behavior_library 策略：自动选择
           - "basic"：取该意图的第一个样式（最简单的行为）
           - "rich"：从该意图的样式池中随机选择

        Args:
            intent: 编组的战术意图
            group_index: 编组序号（1-based）

        Returns:
            选定的行为样式
        """
        # 优先级1：按意图强制指定
        forced_for_intent = self.config.forced_behavior_by_intent.get(intent.value)
        if forced_for_intent is not None:
            return EnemyBehaviorStyle(forced_for_intent)

        # 优先级2：按编组序号指定
        forced = self.config.forced_behavior_styles
        if group_index <= len(forced):
            style = EnemyBehaviorStyle(forced[group_index - 1])
            if style not in BEHAVIOR_LIBRARY[intent]:
                allowed = ", ".join(item.value for item in BEHAVIOR_LIBRARY[intent])
                raise ValueError(
                    f"{style.value} is incompatible with {intent.value}; "
                    f"allowed styles: {allowed}"
                )
            return style

        # 优先级3：根据库模式自动选择
        candidates = BEHAVIOR_LIBRARY[intent]
        if self.config.behavior_library == "basic":
            return candidates[0]  # 基础模式：固定使用第一个样式
        return self.random.choice(candidates)  # 丰富模式：随机选择

    @staticmethod
    def _initial_enemy_velocity(
        intent: Intent,
        style: EnemyBehaviorStyle,
        inward: Vector2,
        tangent: Vector2,
        turn_direction: float,
        scale_factor: float,
    ) -> Vector2:
        """
        计算敌群的初始速度向量

        速度由径向分量（指向/背离保护中心）和切向分量（绕保护中心旋转）组成：
            velocity = inward * radial_speed + tangent * tangent_speed * turn_direction

        不同意图有不同的基础径向/切向速度配置，反映了该意图的战术运动特征：
        - STRIKE:   径向主导（高速逼近），根据样式调整切向分量
        - RECON:    径向+切向平衡（环形侦察）
        - DECOY:    径向主导（假装进攻）
        - BLOCKING: 径向+切向平衡（屏障巡逻）

        Args:
            intent: 战术意图
            style: 具体行为样式
            inward: 指向保护中心的单位向量
            tangent: 切向单位向量（垂直于 inward）
            turn_direction: 转向方向（+1.0 或 -1.0）
            scale_factor: 机动强度缩放因子

        Returns:
            初始速度向量
        """
        if intent == Intent.STRIKE:
            # 打击类：以径向速度为基准(18.0)，切向辅助(3.0)
            radial_speed, tangent_speed = 18.0, 3.0
            if style == EnemyBehaviorStyle.FLANKING_ASSAULT:
                # 侧翼切入：降低径向速度，大幅增加切向速度（迂回机动）
                radial_speed, tangent_speed = 12.0, 14.0
            elif style == EnemyBehaviorStyle.LOITER_THEN_DASH:
                # 盘旋后突击：初始阶段低速盘旋，切向主导
                radial_speed, tangent_speed = 5.0, 12.0
        elif intent == Intent.RECONNAISSANCE:
            # 侦察类：径向和切向平衡，以环形搜索为主
            radial_speed, tangent_speed = 8.0, 9.0
        elif intent == Intent.DECOY:
            # 诱饵类：高径向速度（模拟进攻姿态），低切向速度
            radial_speed, tangent_speed = 17.0, 5.0
        else:  # BLOCKING
            # 阻滞类：中等径向+中等切向（屏障巡逻）
            radial_speed, tangent_speed = 10.0, 9.0

        return add(
            scale(inward, radial_speed * scale_factor),
            scale(tangent, tangent_speed * turn_direction * scale_factor),
        )

    # ==================================================================
    #  敌方运动仿真
    # ==================================================================

    def _step_enemy_groups(self, now: float, dt: float) -> None:
        """
        推进所有敌方编组一个仿真步长

        对每个活跃且未安全化的编组：
        1. 计算编组质心到保护中心的几何关系（距离、方向、切向）
        2. 根据行为样式计算期望速度（_desired_enemy_velocity）
        3. 应用加速度限制，逐步调整当前速度向期望速度靠拢
        4. 应用速度上限限制
        5. 更新编组位置（欧拉积分）
        6. 更新编组成员位置（_update_group_members）

        Args:
            now: 当前仿真时间
            dt: 时间步长
        """
        center = self.engine.config.protected_center
        for group in self.truth_groups.values():
            if group.safe or not group.active:
                continue

            # 1. 计算几何关系
            to_center = subtract(center, group.position)  # 保护中心到编组质心的向量
            inward = normalize(to_center)                  # 指向保护中心的单位向量
            outward = scale(inward, -1.0)                  # 背离保护中心的单位向量
            tangent = perpendicular(inward)                 # 切向单位向量
            radius = norm(to_center)                        # 到保护中心的距离

            # 2. 根据行为样式计算期望速度（核心逻辑）
            desired = limit(
                scale(
                    self._desired_enemy_velocity(
                        group,
                        now,
                        radius,
                        inward,
                        outward,
                        tangent,
                    ),
                    self.config.enemy_speed_scale,
                ),
                self.config.enemy_max_speed,
            )

            # 3. 加速度限制：delta_v = clamp(desired - current, -a*dt, +a*dt)
            # 模拟推进系统的惯性，速度不能瞬间变化
            group.velocity = add(
                group.velocity,
                limit(
                    subtract(desired, group.velocity),
                    self.config.enemy_max_acceleration * dt,
                ),
            )

            # 4. 速度上限限制
            group.velocity = limit(group.velocity, self.config.enemy_max_speed)

            # 5. 更新峰值速度统计
            self.peak_enemy_speed = max(
                self.peak_enemy_speed,
                norm(group.velocity),
            )

            # 6. 欧拉积分更新位置：position += velocity * dt
            group.position = add(group.position, scale(group.velocity, dt))

            # 7. 更新编组成员位置
            self._update_group_members(group, now)

    def _desired_enemy_velocity(
        self,
        group: EnemyGroupTruth,
        now: float,
        radius: float,
        inward: Vector2,
        outward: Vector2,
        tangent: Vector2,
    ) -> Vector2:
        """
        根据敌群的行为样式计算期望速度 -- 这是最长的函数，约180行

        每个行为样式定义了一个速度计算策略，返回期望速度向量：
            desired = inward * radial_component + tangent * tangent_component

        其中：
        - inward: 指向保护中心的单位向量（径向向内为正，向外为负）
        - tangent: 垂直于 inward 的切向单位向量
        - wave = sin(0.24 * now + phase): 全局慢速正弦波，用于添加自然变化
        - direction = turn_direction: ±1.0，控制切向运动方向
        - strength = maneuver_scale: 0.85~1.15，机动强度个体差异

        行为样式按意图分为四大类，每类 4 种：

        Args:
            group: 敌群地面真值
            now: 当前时间
            radius: 到保护中心的距离
            inward: 指向保护中心的单位向量
            outward: 背离保护中心的单位向量
            tangent: 切向单位向量
        """
        style = group.behavior_style
        direction = group.turn_direction
        strength = group.maneuver_scale
        wave = sin(0.24 * now + group.phase)  # 全局慢速正弦波，周期约 26 秒

        # ================================================================
        #  打击类 (STRIKE) -- 四种突防样式
        # ================================================================

        # ---- DIRECT_ASSAULT: 直线强突 ----
        # 速度公式：21.0 * strength * inward + 2.0 * wave * tangent
        # 战术逻辑：以最高径向速度直线冲向保护中心，仅使用小幅正弦波
        #   做微调以增加不确定性。这是最简单但威胁最大的样式。
        if style == EnemyBehaviorStyle.DIRECT_ASSAULT:
            return add(scale(inward, 21.0 * strength), scale(tangent, 2.0 * wave))

        # ---- WEAVING_ASSAULT: 蛇形突防 ----
        # 速度公式：19.0 * strength * inward + 9.0 * sin(0.38*now+phase) * tangent
        # 战术逻辑：沿主进攻方向做大幅蛇形机动，使用专属正弦波（频率 0.38，
        #   周期约 16.5 秒）制造较大的横向摆动。摆动振幅 9.0 较高，
        #   增大了命中难度，适用于突破有拦截火力的防线。
        if style == EnemyBehaviorStyle.WEAVING_ASSAULT:
            return add(
                scale(inward, 19.0 * strength),
                scale(tangent, 9.0 * sin(0.38 * now + group.phase)),
            )

        # ---- FLANKING_ASSAULT: 侧翼切入 ----
        # 两层策略：
        # - 外层（radius > 31/45 * zone_span + protected_radius）：
        #   12.0 * inward + 15.0 * direction * tangent
        #   以切向运动为主、径向为辅的大半径绕行
        # - 内层（突破阈值后）：
        #   24.0 * inward + 3.0 * direction * tangent
        #   大幅加速径向分量，急转向保护中心突击
        # 战术逻辑：先迂回绕到侧翼，再突然转向加速，利用防守方
        #   注意力集中在正面防线的时间窗口。
        if style == EnemyBehaviorStyle.FLANKING_ASSAULT:
            if radius > self._zone_scaled_radius(31.0 / 45.0):
                # 外层：大半径弧线绕行
                return add(
                    scale(inward, 12.0 * strength),
                    scale(tangent, 15.0 * direction),
                )
            # 内层：急转向内突防
            return add(scale(inward, 24.0 * strength), scale(tangent, 3.0 * direction))

        # ---- LOITER_THEN_DASH: 盘旋后突击 ----
        # 两层策略（以 trigger_time 为分界线）：
        # - 待机阶段（now < trigger_time）：
        #   在目标半径附近以切向运动为主盘旋，径向做轨道校正
        #   目标半径 = 19/18 * zone_span + protected_radius（略大于警戒区）
        # - 冲刺阶段（now >= trigger_time）：
        #   25.0 * inward + 4.0 * wave * tangent
        #   大幅加速径向向内，高速冲锋
        # 战术逻辑：模仿真实攻击型无人机的战术 -- 先在安全距离游荡
        #   等待攻击命令，时机成熟后全速冲刺，让防守方措手不及。
        if style == EnemyBehaviorStyle.LOITER_THEN_DASH:
            if now < group.trigger_time:
                # 待机阶段：维持轨道半径，做切向盘旋
                correction = self._scaled_radial_correction(
                    radius, 19.0 / 18.0, 0.035, -4.0, 4.0
                )
                return add(
                    scale(tangent, 13.0 * direction),
                    scale(inward, correction),
                )
            # 冲刺阶段：全速向内冲锋
            return add(scale(inward, 25.0 * strength), scale(tangent, 4.0 * wave))

        # ================================================================
        #  侦察类 (RECONNAISSANCE) -- 四种侦察搜索样式
        # ================================================================
        # 侦察类共有离开时间 = trigger_time + 35.0 秒

        departure_time = group.trigger_time + 35.0

        # ---- ORBIT_SCAN: 环绕侦察 ----
        # - 侦察阶段（now <= departure_time）：
        #   14.0 * direction * tangent + correction * inward
        #   在目标半径(0.6*zone_span)附近以切向为主做环形绕飞
        # - 撤离阶段（now > departure_time）：
        #   18.0 * outward + 3.0 * direction * tangent
        #   掉头向外撤离
        # 战术逻辑：类似卫星环绕侦察，在固定距离做持续监视，
        #   完成任务后快速撤离。
        if style == EnemyBehaviorStyle.ORBIT_SCAN:
            if now > departure_time:
                return add(scale(outward, 18.0), scale(tangent, 3.0 * direction))
            correction = self._scaled_radial_correction(
                radius, 0.6, 0.045, -6.0, 6.0
            )
            return add(
                scale(tangent, 14.0 * direction),
                scale(inward, correction),
            )

        # ---- RACETRACK_PATROL: 跑道式巡察 ----
        # - 侦察阶段（now <= departure_time + 12.0）：
        #   目标半径在 [31/45, 31/45+17/180] 之间以正弦波缓慢变化
        #   切向速度稳定(15.0)，模拟"跑道"形状的巡逻航线
        # - 撤离阶段（now > departure_time + 12.0）：
        #   向外撤离
        # 战术逻辑：类似空中巡逻的跑道航线，在逼近-撤离之间循环，
        #   比固定圆环覆盖更大的径向范围。
        if style == EnemyBehaviorStyle.RACETRACK_PATROL:
            if now > departure_time + 12.0:
                return add(scale(outward, 18.0), scale(tangent, 2.0 * direction))
            target_ratio = (
                31.0 / 45.0
                + 17.0 / 180.0 * sin(0.09 * now + group.phase)
            )
            correction = self._scaled_radial_correction(
                radius, target_ratio, 0.05, -7.0, 7.0
            )
            return add(
                scale(tangent, 15.0 * direction),
                scale(inward, correction),
            )

        # ---- SECTOR_SWEEP: 扇区往返扫描 ----
        # - 侦察阶段（now <= departure_time + 8.0）：
        #   每16秒反转一次切向方向（sweep_direction），模拟扇区扫描
        #   径向在目标半径(59/90*zone)附近做轨道校正
        # - 撤离阶段（now > departure_time + 8.0）：
        #   向外撤离
        # 战术逻辑：模拟雷达的扇区扫描模式，通过周期性换向
        #   覆盖指定扇区，避免遗漏目标。
        if style == EnemyBehaviorStyle.SECTOR_SWEEP:
            if now > departure_time + 8.0:
                return add(scale(outward, 19.0), scale(tangent, 2.0 * direction))
            # 每16秒反转扫描方向
            sweep_direction = direction if int(now / 16.0) % 2 == 0 else -direction
            correction = self._scaled_radial_correction(
                radius, 59.0 / 90.0, 0.045, -6.0, 8.0
            )
            return add(
                scale(tangent, 16.0 * sweep_direction),
                scale(inward, correction),
            )

        # ---- CAUTIOUS_PROBE: 谨慎抵近探测 ----
        # 两阶段循环（44秒周期）：
        # - 逼近阶段（cycle < 24.0 且 radius > 23/45*zone 阈值）：
        #   11.0 * inward + 5.0 * direction * tangent
        #   低速向内逼近
        # - 后退阶段（其他时间）：
        #   10.0 * outward + 8.0 * direction * tangent
        #   低速向外后退
        # - 撤离阶段（now > departure_time + 18.0）：永久撤离
        # 战术逻辑：谨慎的"进-退-进-退"循环探测，试探防守反应，
        #   类似于侦察兵小心翼翼地接近观察目标。
        if style == EnemyBehaviorStyle.CAUTIOUS_PROBE:
            cycle = now % 44.0  # 44秒为完整周期
            if now > departure_time + 18.0:
                return add(scale(outward, 18.0), scale(tangent, 3.0 * direction))
            if cycle < 24.0 and radius > self._zone_scaled_radius(23.0 / 45.0):
                return add(scale(inward, 11.0), scale(tangent, 5.0 * direction))
            return add(scale(outward, 10.0), scale(tangent, 8.0 * direction))

        # ================================================================
        #  诱饵类 (DECOY) -- 四种欺骗敌样式
        # ================================================================

        # ---- FEINT_RETREAT: 单次佯攻撤退 ----
        # - 逼近阶段（now < trigger_time 且 radius > 11/30*zone 阈值）：
        #   19.0 * inward + 7.0 * wave * tangent
        #   高速向内逼近（看起来像真实进攻）
        # - 撤退阶段（到达触发时间或阈值半径后）：
        #   21.0 * outward + 5.0 * wave * tangent
        #   高速向外撤退
        # 战术逻辑：做出进攻姿态吸引防守注意力，在防守方投入资源后
        #   迅速脱离，实现"声东击西"。
        if style == EnemyBehaviorStyle.FEINT_RETREAT:
            if (
                now < group.trigger_time
                and radius > self._zone_scaled_radius(11.0 / 30.0)
            ):
                return add(scale(inward, 19.0), scale(tangent, 7.0 * wave))
            return add(scale(outward, 21.0), scale(tangent, 5.0 * wave))

        # ---- REPEATED_PROBE: 反复试探 ----
        # 两阶段循环（34秒周期）：
        # - 逼近阶段（cycle < 19.0 且 radius > 29/90*zone 阈值）：
        #   19.0 * inward + 6.0 * direction * tangent
        # - 后退阶段：
        #   15.0 * outward + 6.0 * direction * tangent
        # - 超时撤离（now > trigger_time + 55.0）：
        #   22.0 * outward + 3.0 * direction * tangent
        # 战术逻辑：通过反复的逼近-撤退循环消耗防守方精力，
        #   使防守方疲于应对，降低对真正威胁的反应能力。
        if style == EnemyBehaviorStyle.REPEATED_PROBE:
            if now > group.trigger_time + 55.0:
                return add(scale(outward, 22.0), scale(tangent, 3.0 * direction))
            cycle = now % 34.0  # 34秒为完整周期
            radial = (
                inward
                if cycle < 19.0
                and radius > self._zone_scaled_radius(29.0 / 90.0)
                else outward
            )
            speed = 19.0 if radial == inward else 15.0
            return add(scale(radial, speed), scale(tangent, 6.0 * direction))

        # ---- CROSSING_LURE: 横向诱导 ----
        # - 诱导阶段（now <= trigger_time + 28.0）：
        #   17.0 * direction * tangent + correction * inward
        #   大幅切向运动为主要特征，径向做小幅轨道校正
        #   目标轨道 = 23/45 * zone_span + protected_radius
        # - 撤离阶段（now > trigger_time + 28.0）：
        #   19.0 * outward + 10.0 * direction * tangent
        # 战术逻辑：在防线前方左右横向移动，吸引防守方注意力
        #   和追踪资源，相当于在篮球场上不停左右跑动带动防守人。
        if style == EnemyBehaviorStyle.CROSSING_LURE:
            if now > group.trigger_time + 28.0:
                return add(scale(outward, 19.0), scale(tangent, 10.0 * direction))
            correction = self._scaled_radial_correction(
                radius, 23.0 / 45.0, 0.035, -5.0, 7.0
            )
            return add(
                scale(tangent, 17.0 * direction),
                scale(inward, correction),
            )

        # ---- LATE_BREAK: 深度逼近后急转 ----
        # - 逼近阶段（now < trigger_time 且 radius > 7/30*zone）：
        #   20.0 * inward + 3.0 * wave * tangent
        #   高速深度逼近（几乎到禁区边缘）
        # - 急转阶段（到达触发时间或阈值后）：
        #   23.0 * outward + 13.0 * direction * tangent
        #   高速向外 + 大幅切向 = 剧烈转向撤离
        # 战术逻辑：最具欺骗性的策略 -- 极限逼近制造危急感，
        #   吸引防守方投入全部资源，然后在最后一刻急转弯逃离，
        #   使防守方资源被完全浪费在错误的时间点上。
        if style == EnemyBehaviorStyle.LATE_BREAK:
            if (
                now < group.trigger_time
                and radius > self._zone_scaled_radius(7.0 / 30.0)
            ):
                return add(scale(inward, 20.0), scale(tangent, 3.0 * wave))
            return add(scale(outward, 23.0), scale(tangent, 13.0 * direction))

        # ================================================================
        #  阻滞类 (BLOCKING) -- 四种屏障样式
        # ================================================================

        # ---- CIRCULAR_BLOCKADE: 环形阻滞 ----
        # 速度公式：15.0 * direction * tangent + correction * inward
        # 目标轨道 = 11/30 * zone_span + protected_radius（约在警戒区30%深度处）
        # 战术逻辑：在固定半径上形成环形巡逻线，阻挡防守方穿越此区域
        #   去处理其他方向的敌群。
        if style == EnemyBehaviorStyle.CIRCULAR_BLOCKADE:
            correction = self._scaled_radial_correction(
                radius, 11.0 / 30.0, 0.05, -6.0, 7.0
            )
            return add(
                scale(tangent, 15.0 * direction),
                scale(inward, correction),
            )

        # ---- SHUTTLE_SCREEN: 往返屏障 ----
        # 速度公式：17.0 * shuttle_direction * tangent + correction * inward
        # 每14秒反转一次切向方向，快速来回穿梭
        # 目标轨道 = 19/45 * zone_span + protected_radius
        # 战术逻辑：通过快速横向穿梭形成比固定环形更动态的屏障，
        #   类似于网球中的左右跑动覆盖底线。
        if style == EnemyBehaviorStyle.SHUTTLE_SCREEN:
            shuttle_direction = direction if int(now / 14.0) % 2 == 0 else -direction
            correction = self._scaled_radial_correction(
                radius, 19.0 / 45.0, 0.055, -6.0, 8.0
            )
            return add(
                scale(tangent, 17.0 * shuttle_direction),
                scale(inward, correction),
            )

        # ---- INTERCEPT_SCREEN: 迎击式掩护 ----
        # 两层策略：
        # - 外层（radius > 22/45*zone 阈值）：
        #   14.0 * inward + 7.0 * direction * tangent
        #   主动向内推进（迎击姿态）
        # - 内层（突破阈值后）：
        #   18.0 * direction * tangent + 3.0 * sin(0.17*now+phase) * inward
        #   转为大幅切向运动 + 小幅径向振荡
        # 战术逻辑：从外层区域主动迎向防守方，迫使防守方优先处理
        #   这支力量，到达一定位置后转为巡逻掩护其他敌群。
        if style == EnemyBehaviorStyle.INTERCEPT_SCREEN:
            if radius > self._zone_scaled_radius(22.0 / 45.0):
                return add(scale(inward, 14.0), scale(tangent, 7.0 * direction))
            return add(
                scale(tangent, 18.0 * direction),
                scale(inward, 3.0 * sin(0.17 * now + group.phase)),
            )

        # ---- SPIRAL_BLOCKADE: 螺旋压迫 ----
        # 速度公式：14.0 * direction * tangent + correction * inward
        # 目标轨道 = 29/90 + 13/180 * sin(0.07*now+phase)
        #   以极低频率(0.07，周期约90秒)在警戒区中段缓慢螺旋变化
        # 战术逻辑：通过缓慢缩小的螺旋运动逐渐逼近防线，
        #   持续施加压力压缩防守方的调度空间。
        if style == EnemyBehaviorStyle.SPIRAL_BLOCKADE:
            target_ratio = (
                29.0 / 90.0
                + 13.0 / 180.0 * sin(0.07 * now + group.phase)
            )
            correction = self._scaled_radial_correction(
                radius, target_ratio, 0.05, -7.0, 9.0
            )
            return add(
                scale(tangent, 14.0 * direction),
                scale(inward, correction),
            )

        raise ValueError(f"Unhandled enemy behavior style: {style}")

    def _scaled_radial_correction(
        self,
        radius: float,
        target_ratio: float,
        reference_gain: float,
        lower: float,
        upper: float,
    ) -> float:
        """
        计算径向轨道校正量

        用于使敌群维持在一个目标径向距离附近。当实际距离偏离目标时，
        产生一个与偏差成比例的径向校正速度。

        公式：
            target_radius = protected_radius + target_ratio * zone_span
            gain = reference_gain * 900.0 / zone_span
            correction = clamp((radius - target_radius) * gain, lower, upper)

        其中 zone_span = warning_radius - protected_radius（警戒区宽度）

        gain 的计算考虑了 zone_span 的影响：相同比例偏差在不同 zone_span 下
        需要不同的校正强度。除以 900 使得在默认 zone_span=900 时 gain=reference_gain。

        Args:
            radius: 当前到保护中心的距离
            target_ratio: 目标半径的比例（归一化到 [0, 1]，0=保护区边界，1=警戒区边界）
            reference_gain: 参考增益（在 zone_span=900 时的实际增益值）
            lower: 校正量的下界（负值=向外校正）
            upper: 校正量的上界（正值=向内校正）

        Returns:
            径向校正速度（被钳位到 [lower, upper] 范围内）
        """
        target_radius = self._zone_scaled_radius(target_ratio)
        zone_span = self.config.warning_radius - self.config.protected_radius
        # 增益自适应：zone_span 越大，增益越小（更宽的警戒区需要更温和的校正）
        gain = reference_gain * 900.0 / zone_span
        # 比例控制：偏差 * 增益，限制在 [lower, upper] 范围内
        return max(lower, min(upper, (radius - target_radius) * gain))

    def _zone_scaled_radius(self, normalized_radius: float) -> float:
        """
        将归一化半径转换为实际半径

        公式：
            actual_radius = protected_radius + normalized_radius * zone_span

        其中 zone_span = warning_radius - protected_radius

        normalized_radius = 0.0 -> 保护区边界
        normalized_radius = 1.0 -> 警戒区边界
        normalized_radius > 1.0 -> 警戒区外

        Args:
            normalized_radius: 归一化半径（0-1范围内代表保护区到警戒区之间）

        Returns:
            实际绝对半径值（米）
        """
        zone_span = self.config.warning_radius - self.config.protected_radius
        return self.config.protected_radius + normalized_radius * zone_span

    def _update_group_members(self, group: EnemyGroupTruth, now: float) -> None:
        """
        根据编组质心更新所有成员的位置和速度

        每个成员的位置 = 编组质心位置 + 相对偏移
        相对偏移是圆形编队：成员在编组质心周围以编队半径为半径均匀分布，
        同时编队整体随时间缓慢旋转（0.08 * now 的角速度）。

        成员索引的奇偶性决定编队半径（30m 或 35m），增加编队的层次感。

        Args:
            group: 敌群地面真值
            now: 当前仿真时间
        """
        count = len(group.member_ids)
        for index, member_id in enumerate(group.member_ids):
            # 每个成员的角度 = 基础相位 + 均匀偏移 + 时间旋转
            angle = group.phase + 2.0 * pi * index / count + 0.08 * now
            # 编队半径有微小的奇偶交替差异（30m vs 35m）
            radius = 30.0 + 5.0 * (index % 2)
            offset = (radius * cos(angle), radius * sin(angle))
            member = self.enemy_members[member_id]
            member.position = add(group.position, offset)
            member.velocity = group.velocity  # 成员速度与编组质心一致
            member.active = not group.safe

    # ==================================================================
    #  观测模拟
    # ==================================================================

    def _observe_groups(self) -> list[EnemyGroup]:
        """
        对所有活跃敌群进行带噪声观测和意图识别 -- 模拟真实传感器

        观测模型包含两个不确定性来源：

        1. **观测噪声模型**：
           每个敌群的真实位置和速度分别叠加上零均值高斯噪声：
              observed_position[i] = truth_position[i] + N(0, σ_pos²)
              observed_velocity[i] = truth_velocity[i] + N(0, σ_vel²)

           其中 σ_pos = observation_position_noise (默认 7.0m)
                σ_vel = observation_velocity_noise (默认 1.2m/s)

           物理含义：模拟雷达/光电传感器的测距误差和多普勒测速误差。
           噪声独立施加到 x 和 y 两个维度上。

        2. **丢包模拟**（Observation Dropout）：
           以 observation_dropout_probability (默认 0.02) 的概率，
           本帧不获取新观测，而是复用上一帧的估计值：
              if random() < p_dropout and group in latest_estimates:
                  observation = latest_estimates[group_id]  # 复用旧观测

           物理含义：模拟传感器链路的中断（电磁干扰、遮挡、多径效应等），
           在2%的概率下丢失当前帧的新数据。

        3. **意图识别**：
           每帧将带噪声的观测输入 OnlineIntentRecognizer，后者使用
           贝叶斯滤波器/HMM 跟踪并更新对各敌群意图的置信度分布。

        4. **威胁等级计算** (_threat_level)：
           基于观测位置和速度，计算综合威胁评分。

        Returns:
           带噪声的 EnemyGroup 观测列表（我方视角的敌群估计）
        """
        observations: list[EnemyGroup] = []
        for group in self.truth_groups.values():
            if group.safe or not group.active:
                continue

            # ---- 丢包模拟 ----
            # 有 p_dropout 概率使用上一帧的旧估计值
            if (
                self.random.random()
                < self.config.observation_dropout_probability
                and group.group_id in self.latest_estimates
            ):
                previous = self.latest_estimates[group.group_id]
                observations.append(previous)
                continue

            # ---- 位置观测噪声 ----
            # 每个维度独立添加高斯噪声 N(0, σ_pos²)
            observed_position = (
                group.position[0]
                + self.random.gauss(0.0, self.config.observation_position_noise),
                group.position[1]
                + self.random.gauss(0.0, self.config.observation_position_noise),
            )

            # ---- 速度观测噪声 ----
            # 每个维度独立添加高斯噪声 N(0, σ_vel²)
            observed_velocity = (
                group.velocity[0]
                + self.random.gauss(0.0, self.config.observation_velocity_noise),
                group.velocity[1]
                + self.random.gauss(0.0, self.config.observation_velocity_noise),
            )

            # ---- 意图识别 ----
            # 将带噪声的位置和速度输入识别器，更新置信度分布
            belief = self.recognizer.update(
                group.group_id,
                observed_position,
                observed_velocity,
                len(group.member_ids),
            )

            # ---- 威胁等级计算 ----
            threat = self._threat_level(observed_position, observed_velocity)

            # 构建观测结果
            observation = EnemyGroup(
                group_id=group.group_id,
                position=observed_position,
                velocity=observed_velocity,
                size=len(group.member_ids),
                intent_probabilities=belief,
                threat_level=threat,
            )
            self.latest_estimates[group.group_id] = observation
            observations.append(observation)

        return observations

    def _threat_level(self, position: Vector2, velocity: Vector2) -> float:
        """
        计算威胁等级 -- 综合位置和速度的威胁评分

        威胁等级公式（取值范围 [0.05, 1.0]）：

            proximity = clamp(14/15 - 3/5 * normalized_distance, 0, 1)
            approach  = clamp(inward_speed / 20.0, 0, 1)
            threat    = clamp(0.25 + 0.5 * proximity + 0.35 * approach, 0.05, 1)

        其中：
        - normalized_distance = (distance - protected_radius) / zone_span
          归一化距离：0 = 在保护区边界，1 = 在警戒区边界

        - proximity（接近度）：
          越接近保护区中心，值越大。在保护区边界(normalized=0)时 ≈ 0.93，
          在警戒区边界(normalized=1)时 ≈ 0.33。

        - approach（进近速率）：
          inward_speed 越大（越快速接近），值越大。速度为20m/s时达到1.0。

        - 整体威胁 = 0.25(基线) + 0.5(接近度贡献) + 0.35(进近速率贡献)
          接近度的权重(0.5)高于进近速率(0.35)，体现了"位置比速度更重要"
          的威胁评估哲学。

        Args:
            position: 目标位置
            velocity: 目标速度

        Returns:
            威胁等级，范围 [0.05, 1.0]，越大越危险
        """
        to_center = subtract(self.engine.config.protected_center, position)
        distance_to_center = norm(to_center)
        # 径向向内速度分量：正值 = 正在接近，负值 = 正在远离
        inward_speed = dot(velocity, normalize(to_center))
        zone_span = self.config.warning_radius - self.config.protected_radius

        # 归一化距离：0(保护区边界) ~ 1(警戒区边界)
        normalized_distance = (
            distance_to_center - self.config.protected_radius
        ) / zone_span

        # 接近度 = 14/15 - 3/5 * normalized_distance，钳位到 [0, 1]
        proximity = max(
            0.0,
            min(1.0, 14.0 / 15.0 - 3.0 / 5.0 * normalized_distance),
        )

        # 进近速率 = inward_speed / 20.0，钳位到 [0, 1]
        # 20 m/s 作为最大进近速率的参考值
        approach = max(0.0, min(1.0, inward_speed / 20.0))

        # 综合威胁评分，钳位到 [0.05, 1.0]
        return max(0.05, min(1.0, 0.25 + 0.5 * proximity + 0.35 * approach))

    # ==================================================================
    #  任务效果评估
    # ==================================================================

    def _evaluate_task_effects(self, now: float) -> AllocationPlan | None:
        """
        评估任务执行效果 -- 判断打击/围捕/跟踪任务是否满足完成条件

        对每个活跃任务，检查其完成条件：

        ---- 打击任务 (STRIKE) 完成条件 ----
        条件1：进入打击效果半径内的我方无人机数 >= 敌方活跃成员数
              即"每架敌机至少有1架我方无人机在打击范围内"
        条件2：条件1持续满足 >= 打击完成时间（strike_completion_time）
        两个条件同时满足 -> 标记敌群为 neutralized（消灭）

        ---- 围捕任务 (CAPTURE) 完成条件 ----
        条件1：已到达围捕槽位的我方无人机数 >= 任务所需最小无人机数
              围捕槽位 = 敌群质心 + capture_radius * (cos(role_angle), sin(role_angle))
              到达判定 = 无人机距槽位距离 <= capture_slot_tolerance
        条件2：条件1持续满足 >= capture_dwell_time
        两个条件同时满足 -> 标记敌群为 controlled（控制/围捕）

        ---- 跟踪任务 (TRACK) 完成条件 ----
        跟踪任务为持续性任务，不设完成条件。当驻留时间超时后自动升级。

        ---- 通用机制 ----
        - effect_dwell 字典跟踪每个任务的条件满足持续时间
        - 条件一旦不满足，驻留时间清零（防止"断断续续"满足也能完成）
        - 任务完成后通过 apply_feedback 通知分配引擎更新状态

        Args:
            now: 当前仿真时间

        Returns:
            如有任务完成，返回更新后的分配方案；否则返回 None
        """
        latest_plan: AllocationPlan | None = None

        for task in list(self.engine.active_tasks()):
            truth = self.truth_groups.get(task.group_id)

            # 跳过已安全化或未满足最低分配要求的任务
            if truth is None or truth.safe or not task.is_satisfied:
                self.effect_dwell.pop(task.task_id, None)
                task.execution_progress_seconds = 0.0
                continue

            assigned = [
                self.engine.drones[drone_id]
                for drone_id in task.assigned_roles
                if drone_id in self.engine.drones
            ]
            satisfied = False
            required_dwell = 0.0

            if task.mode == ResponseMode.STRIKE:
                # ====== 打击任务判定 ======
                # 条件1：计算在打击效果半径内的我方无人机数
                close_count = sum(
                    distance(drone.position, truth.position)
                    <= self.config.strike_effect_radius
                    for drone in assigned
                )
                # 获取敌方活跃成员数
                enemy_count = sum(
                    self.enemy_members[member_id].active
                    for member_id in truth.member_ids
                )
                # 我方接近数 >= 敌方活跃数 则条件1满足
                satisfied = close_count >= enemy_count
                # 计算所需驻留时间：考虑兵力优势的加速效应
                required_dwell = self._strike_completion_time(
                    close_count,
                    enemy_count,
                )

            elif task.mode == ResponseMode.CAPTURE:
                # ====== 围捕任务判定 ======
                capture_radius = self.controller.capture_radius
                capture_tolerance = self.config.capture_slot_tolerance

                # 边界条件：如果已经没有活跃成员，直接判定满足
                if not any(
                    self.enemy_members[member_id].active
                    for member_id in truth.member_ids
                ):
                    satisfied = True
                else:
                    # 条件1：计算到达围捕槽位的无人机数
                    slot_count = 0
                    for drone in assigned:
                        # 从角色获取围捕角度
                        angle = ROLE_ANGLES.get(drone.current_role or "", 0.0)
                        # 围捕槽位 = 敌群质心 + 围捕半径 * (cos(angle), sin(angle))
                        slot = add(
                            truth.position,
                            (
                                capture_radius * cos(angle),
                                capture_radius * sin(angle),
                            ),
                        )
                        # 检查是否到达槽位（距离 <= 容差）
                        if distance(drone.position, slot) <= capture_tolerance:
                            slot_count += 1
                    # 到达槽位数 >= 所需最小无人机数 则条件1满足
                    satisfied = slot_count >= task.requirement.min_agents
                required_dwell = self.config.capture_dwell_time

            else:
                # ====== 跟踪任务：不设完成条件 ======
                self.effect_dwell.pop(task.task_id, None)
                task.execution_progress_seconds = 0.0
                continue

            # ---- 驻留时间累积 ----
            if satisfied:
                # 条件满足：累积驻留时间
                dwell = self.effect_dwell.get(task.task_id, 0.0) + self.config.dt
                self.effect_dwell[task.task_id] = dwell
                task.execution_progress_seconds = dwell
            else:
                # 条件不满足：驻留时间归零（防止断断续续也能完成）
                self.effect_dwell[task.task_id] = 0.0
                task.execution_progress_seconds = 0.0
                continue

            # ---- 完成判定 ----
            # 驻留时间 >= 所需时间 则任务完成
            if self.effect_dwell[task.task_id] + 1e-9 < required_dwell:
                continue

            # 标记完成并生成反馈
            if task.mode == ResponseMode.STRIKE:
                truth.neutralized = True
                outcome_label = "打击完成"
            else:
                truth.controlled = True
                outcome_label = "围捕完成"

            truth.active = False
            # 同步停用所有成员
            for member_id in truth.member_ids:
                self.enemy_members[member_id].active = False

            self.events.append(f"t={now:.1f}s {truth.group_id} {outcome_label}")

            # 通知分配引擎任务已完成
            latest_plan = self.engine.apply_feedback(
                ExecutionFeedback(
                    task_id=task.task_id,
                    outcome=FeedbackOutcome.COMPLETED,
                    timestamp=now,
                    drone_positions={
                        drone.drone_id: drone.position for drone in assigned
                    },
                    reason="closed_loop_effect_condition_met",
                )
            )
            self.effect_dwell.pop(task.task_id, None)

        return latest_plan

    def _strike_completion_time(
        self,
        friendly_count: int,
        enemy_count: int,
    ) -> float:
        """
        计算打击完成所需时间 -- 考虑兵力优势的非线性加速

        核心公式：
            advantage_ratio = friendly_count / enemy_count
            scaled_time     = strike_dwell_time / (advantage_ratio ^ strike_advantage_exponent)
            completion_time = max(strike_min_dwell_time, scaled_time)

        物理含义：
        - 当 1:1 对战时（ratio=1），完成时间 = strike_dwell_time（默认6秒）
        - 当 2:1 优势时（ratio=2），完成时间 = 6 / (2^1.2) ≈ 6 / 2.30 ≈ 2.6秒
        - 当 3:1 优势时（ratio=3），完成时间 = 6 / (3^1.2) ≈ 6 / 3.74 ≈ 1.6秒

        exponent > 1 (1.2) 意味着兵力优势的边际收益递减：
        从 1:1 到 2:1 的收益大于从 2:1 到 3:1 的收益。

        无论兵力优势多大，完成时间不低于 strike_min_dwell_time（默认1.5秒），
        体现杀伤链的最短物理完成时间。

        如果 friend_count < enemy_count（兵力劣势），返回无穷大（无法完成）。

        Args:
            friendly_count: 在打击范围内的我方无人机数
            enemy_count: 敌方活跃成员数

        Returns:
            所需打击时间（秒），或无穷大（兵力劣势、无法完成）
        """
        if enemy_count <= 0:
            return 0.0
        if friendly_count < enemy_count:
            return float("inf")  # 兵力劣势，永远无法完成
        advantage_ratio = friendly_count / enemy_count
        scaled_time = self.config.strike_dwell_time / (
            advantage_ratio ** self.config.strike_advantage_exponent
        )
        return max(self.config.strike_min_dwell_time, scaled_time)

    # ==================================================================
    #  状态同步与终止判定
    # ==================================================================

    def _synchronize_truth_outcomes(self) -> None:
        """
        将分配引擎中的结果同步到地面真值

        当分配引擎通过 dwell escalation（驻留超时自动升级）等方式标记了
        敌群为 neutralized 或 controlled 时，需要同步到地面真值。
        这确保了"上帝视角"数据和"我方视角"数据的一致性。
        """
        for group_id, estimate in self.engine.groups.items():
            truth = self.truth_groups.get(group_id)
            if truth is None:
                continue
            if estimate.neutralized:
                truth.neutralized = True
                truth.active = False
            if estimate.controlled:
                truth.controlled = True
                truth.active = False

    def _mark_safe_departures(self) -> bool:
        """
        标记已撤离的敌群 -- 检查是否所有条件满足

        撤离条件：
        1. 敌群距离保护中心 >= departure_radius（撤离圈半径）
        2. 敌群速度方向向外（outward_speed > 1.0 m/s）

        只有同时满足距离开 + 方向向外两个条件，才认为敌群是在主动撤离
        而非在撤离圈边界徘徊。

        Returns:
            True 如果有敌群被标记为撤离，否则 False
        """
        changed = False
        safe_radius = self.engine.config.departure_radius
        for group in self.truth_groups.values():
            if group.safe or not group.active:
                continue
            radius = norm(group.position)
            # outward_speed: 速度在径向向外方向上的分量
            # 正值 = 正在远离保护中心
            outward_speed = dot(group.velocity, normalize(group.position))
            if radius >= safe_radius and outward_speed > 1.0:
                group.escaped = True
                group.active = False
                for member_id in group.member_ids:
                    self.enemy_members[member_id].active = False
                self.events.append(
                    f"{group.group_id} 已越过撤离圈 R={safe_radius:.0f} m"
                )
                changed = True
        return changed

    def _breached_protected_area(self) -> bool:
        """
        检查是否有敌方无人机突破保护区

        遍历所有活跃的敌方个体成员，检查其是否进入保护区。
        保护区的定义：距保护中心 <= protected_radius。

        一旦任何敌机进入保护区，仿真立即以失败终止。

        Returns:
            True 如果保护区被突破，否则 False
        """
        center = self.engine.config.protected_center
        radius = self.engine.config.protected_radius
        for member in self.enemy_members.values():
            if member.active and distance(member.position, center) <= radius:
                self.events.append(f"{member.member_id} 突破保护区")
                return True
        return False

    def _record_new_dwell_escalations(self, now: float) -> None:
        """
        记录新的驻留时间超时升级事件 -- 防止重复报告

        当敌群在警戒区停留时间超过 max_warning_zone_dwell_time 时，
        系统自动将响应模式从跟踪(TRACK)升级为围捕(CAPTURE)或打击(STRIKE)。

        本方法检查是否触发了新的升级，并记录对应的事件日志。
        使用 reported_dwell_escalations 集合避免对同一升级重复记录。

        Args:
            now: 当前仿真时间
        """
        for group_id in self.truth_groups:
            if group_id in self.reported_dwell_escalations:
                continue
            mode = self.engine.dwell_escalation_mode(group_id)
            if mode is None:
                continue
            reason = self.engine.dwell_escalation_reason(group_id) or ""
            idle_text = next(
                (
                    part
                    for part in reason.split(":")
                    if part.startswith("idle=")
                ),
                "idle=?",
            )
            self.events.append(
                f"t={now:.1f}s {group_id} 警戒区驻留超时，"
                f"{idle_text.replace('idle=', '空闲=')}，升级为"
                f"{'围捕' if mode == ResponseMode.CAPTURE else '打击'}"
            )
            self.reported_dwell_escalations.add(group_id)

    def _record_frame(self, now: float, event: str) -> None:
        """
        记录一帧完整的仿真状态快照

        将当前时刻所有实体的状态（我方无人机、敌方无人机、敌群、任务）
        组织为 SimulationFrame 数据结构，追加到 frames 列表中。

        每个字段的含义和来源：
        - friendly: 每架我方无人机的位置、速度、当前任务和角色
        - enemy: 每架敌方成员的真实位置、速度和活跃状态
        - groups: 每个敌群的意图、行为样式、观测估计和状态
        - tasks: 每个活跃任务的状态和分配情况

        Args:
            now: 当前仿真时间
            event: 当前帧的事件描述
        """
        # 构建我方状态快照
        friendly = []
        for drone in self.engine.drones.values():
            task = self.engine.tasks.get(drone.current_task_id or "")
            friendly.append(
                FriendlyFrameState(
                    drone_id=drone.drone_id,
                    position=drone.position,
                    velocity=drone.velocity,
                    task_id=drone.current_task_id,
                    role=drone.current_role,
                    mode=task.mode if task else None,
                    target_group_id=task.group_id if task else None,
                )
            )

        # 构建敌方状态快照
        enemies = [
            EnemyFrameState(
                member_id=member.member_id,
                group_id=member.group_id,
                position=member.position,
                velocity=member.velocity,
                active=member.active,
            )
            for member in self.enemy_members.values()
        ]

        # 构建敌群状态快照（含观测信息）
        groups = []
        for group in self.truth_groups.values():
            estimate = self.latest_estimates.get(group.group_id)
            if estimate is None:
                # 没有观测估计时使用真实值（退化情况）
                estimated_position = group.position
                estimated_velocity = group.velocity
                belief = {intent: 0.25 for intent in Intent}
            else:
                estimated_position = estimate.position
                estimated_velocity = estimate.velocity
                belief = dict(estimate.intent_probabilities)

            # 确定当前结果标签
            outcome = (
                "neutralized"
                if group.neutralized
                else "controlled"
                if group.controlled
                else "departed"
                if group.escaped
                else "active"
            )

            groups.append(
                GroupFrameState(
                    group_id=group.group_id,
                    true_intent=group.intent,
                    behavior_style=group.behavior_style,
                    estimated_position=estimated_position,
                    estimated_velocity=estimated_velocity,
                    belief=belief,
                    warning_dwell_time=self.engine.warning_zone_dwell_time(
                        group.group_id,
                        now,
                    ),
                    escalation_mode=self.engine.dwell_escalation_mode(
                        group.group_id
                    ),
                    active=group.active,
                    outcome=outcome,
                )
            )

        # 构建任务状态快照
        tasks = [
            TaskFrameState(
                task_id=task.task_id,
                group_id=task.group_id,
                mode=task.mode,
                status=task.status,
                assigned_drone_ids=tuple(sorted(task.assigned_roles)),
                minimum_agents=task.requirement.min_agents,
            )
            for task in self.engine.tasks.values()
            if task.is_active
        ]

        # 创建帧快照并记录
        self.frames.append(
            SimulationFrame(
                time=now,
                protected_radius=self.engine.config.protected_radius,
                warning_radius=self.engine.config.warning_radius,
                departure_radius=self.engine.config.departure_radius,
                max_warning_zone_dwell_time=(
                    self.engine.config.max_warning_zone_dwell_time
                ),
                friendly=tuple(friendly),
                enemy=tuple(enemies),
                groups=tuple(groups),
                tasks=tuple(tasks),
                event=event,
            )
        )

    def _intent_summary(self) -> str:
        """
        生成敌群意图和行为样式的汇总信息

        格式："隐藏意图与行为样式生成: RED-1:strike/direct_assault, RED-2:reconnaissance/orbit_scan, ..."

        Returns:
            格式化的意图和行为样式汇总字符串
        """
        values = ", ".join(
            f"{group_id}:{group.intent.value}/{group.behavior_style.value}"
            for group_id, group in self.truth_groups.items()
        )
        return f"隐藏意图与行为样式生成: {values}"


def main() -> None:
    """
    仿真入口函数

    使用命令行参数启动闭环仿真并生成可视化动画。

    命令行参数：
        --seed: 随机种子 (default: 7)
        --allocator: 分配器类型，可选 greedy/exact/pso (default: greedy)
        --max-time: 最大仿真时间 (default: 180.0)
        --output: 输出动画路径 (default: outputs/closed_loop.gif)

    输出：
        - 仿真结果指标（成功/失败、持续时间等）
        - 可视化的 GIF 动画
    """
    from .simulation_visualization import save_simulation_animation

    parser = argparse.ArgumentParser(description="Run the closed-loop UAV simulation")
    parser.add_argument("--seed", type=int, default=7,
                        help="随机种子（保证结果可复现）")
    parser.add_argument(
        "--allocator",
        choices=("greedy", "exact", "pso"),
        default="greedy",
        help="任务分配算法：greedy(贪心), exact(精确最优), pso(粒子群优化)",
    )
    parser.add_argument("--max-time", type=float, default=180.0,
                        help="最大仿真时间（秒）")
    parser.add_argument("--output", default="outputs/closed_loop.gif",
                        help="输出 GIF 动画路径")
    args = parser.parse_args()

    simulation = ClosedLoopSimulation(
        ClosedLoopConfig(seed=args.seed, max_time=args.max_time),
        allocator=args.allocator,
    )
    result = simulation.run()
    output = save_simulation_animation(result, args.output)
    print(f"result={'success' if result.success else 'failure'}")
    print(f"reason={result.reason}, duration={result.duration:.1f}s")
    print(f"hidden_intents={{{', '.join(f'{key}: {value.value}' for key, value in result.hidden_intents.items())}}}")
    print(f"hidden_behaviors={{{', '.join(f'{key}: {value.value}' for key, value in result.hidden_behaviors.items())}}}")
    print(f"animation={output}")
    print(f"metrics={result.metrics}")


if __name__ == "__main__":
    main()
