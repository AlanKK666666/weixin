"""
数据结构定义 — 航天器状态、角色、阵营、事件、环境配置

坐标系约定 (LVLH):
  x: 径向 (radial), 地心指向参考星方向为正
  y: 沿迹 (along-track), 速度方向为正
  z: 法向 (cross-track), 轨道面法向, 完成右手系
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional
import numpy as np


# ═══════════════════════ 枚举类型 ═══════════════════════

class Team(Enum):
    RED = "red"
    BLUE = "blue"


class Role(Enum):
    """航天器角色"""
    # 红方角色
    HVT_ESCAPE = "hvt_escape"           # 高价值目标-逃逸型 (燃料多)
    HVT_CONFRONT = "hvt_confront"       # 高价值目标-对向型 (燃料少)
    HVT_STATION = "hvt_station"         # 高价值目标-保轨型 (燃料中)
    INTERCEPTOR = "interceptor"         # 拦截者-撞击蓝方 (同归于尽)
    PUSHER = "pusher"                   # 推挤者-靠近蓝方使其偏离
    FORMATION = "formation"             # 编队防御者-组成防御阵型
    # 蓝方角色
    ATTACKER = "attacker"               # 攻击者-逼近HVT


class Status(Enum):
    ACTIVE = "active"                   # 正常运行
    FUEL_DEPLETED = "fuel_depleted"     # 燃料耗尽, 仍在轨漂移
    CAPTURED = "captured"               # 被捕获 (蓝方被红方防御者捕获)
    DESTROYED = "destroyed"             # 被撞毁 (与拦截者碰撞)
    HVT_CAPTURED = "hvt_captured"       # HVT被蓝方逼近成功
    OUT_OF_BOUNDS = "out_of_bounds"     # 越界失效


# ═══════════════════════ 航天器状态 ═══════════════════════

@dataclass
class SpacecraftState:
    """单颗航天器完整状态"""
    sc_id: str                          # 唯一标识: "red_0" ~ "red_9", "blue_0" ~ "blue_9"
    team: Team
    role: Role
    position: np.ndarray                # [x, y, z]  LVLH坐标, 单位 m
    velocity: np.ndarray                # [vx, vy, vz] LVLH坐标, 单位 m/s
    fuel: float                         # 剩余 Δv 预算, 单位 m/s
    status: Status = Status.ACTIVE
    is_hvt: bool = False                # 是否为高价值目标

    def alive(self) -> bool:
        """是否仍在场（含燃料耗尽但还在漂移的）"""
        return self.status in (Status.ACTIVE, Status.FUEL_DEPLETED)

    def can_thrust(self) -> bool:
        """是否还能施加推力"""
        return self.status == Status.ACTIVE and self.fuel > 0


# ═══════════════════════ 事件记录 ═══════════════════════

@dataclass
class Event:
    """单个事件"""
    step: int
    time: float                         # 仿真时间 s
    event_type: str                     # "collision", "blue_captures_hvt",
                                        # "red_captures_blue", "fuel_depleted", "out_of_bounds"
    involved: List[str]                 # 涉及的航天器ID
    detail: str = ""                    # 补充说明


# ═══════════════════════ 环境配置 ═══════════════════════

@dataclass
class EnvConfig:
    """
    环境配置 — 所有可调参数集中在此
    
    修改此处的默认值即可调整整个仿真的参数,
    也可以在创建时传入自定义值: EnvConfig(max_steps=2000, ...)
    """

    # ── 参考轨道 ──
    ref_a: float = 7000e3               # m, 参考圆轨道半长轴 (~622km LEO)
    mu: float = 3.986004418e14          # m³/s², 地球引力常数

    # ── 时间 ──
    dt_ctrl: float = 10.0               # s, 控制周期 (= step() 调用间隔)
    dt_integ: float = 1.0               # s, RK4 积分子步长
    max_steps: int = 1000               # 最大步数

    # ── 航天器通用参数 ──
    num_per_team: int = 10
    sc_mass: float = 100.0              # kg (恒定质量, 不随燃料变化)
    max_accel: float = 0.01             # m/s², 最大控制加速度

    # ── 燃料 (Δv 预算, 每颗星可不同) ──
    default_fuel: float = 100.0         # m/s
    fuel_hvt_escape: float = 150.0      # 逃逸型HVT, 燃料多
    fuel_hvt_confront: float = 50.0     # 对向型HVT, 燃料少
    fuel_hvt_station: float = 100.0     # 保轨型HVT, 燃料中
    fuel_interceptor: float = 80.0      # 拦截者
    fuel_pusher: float = 90.0           # 推挤者
    fuel_formation: float = 70.0        # 编队防御者
    fuel_attacker: float = 120.0        # 蓝方攻击者 (实际 ±20% 随机)

    # ── 事件阈值 ──
    collision_radius: float = 20.0      # m, 碰撞半径 (拦截者撞击)
    hvt_capture_radius: float = 100.0   # m, 蓝方逼近HVT的捕获半径
    defender_capture_radius: float = 30.0  # m, 红方防御者捕获蓝方的半径
    max_red_captures: int = 2           # 红方防御者最多捕获蓝方次数
    max_range: float = 50000.0          # m, 越界距离

    # ── 初始布局 ──
    hvt_escape_pos: np.ndarray = field(
        default_factory=lambda: np.array([0., -3000., 500.]))
    hvt_confront_pos: np.ndarray = field(
        default_factory=lambda: np.array([200., -1000., -300.]))
    hvt_station_pos: np.ndarray = field(
        default_factory=lambda: np.array([-100., -4000., 0.]))

    red_defender_center: np.ndarray = field(
        default_factory=lambda: np.array([0., -2500., 0.]))
    red_defender_spread: float = 1500.0  # m

    blue_center: np.ndarray = field(
        default_factory=lambda: np.array([0., 5000., 0.]))
    blue_spread: float = 1000.0          # m
    init_vel_spread: float = 0.3         # m/s, 初始速度随机扰动

    # ── 研究内容一：蓝方三层模型（任务/决策/行动）──
    blue_control_backend: str = "auto"   # open_loop | admm_closed_loop | auto
    enable_preference_auction: bool = True
    enable_open_loop_alm_penalty: bool = True
    enable_fuel_time_window: bool = True
    fuel_time_window_steps: int = 6
    fuel_time_cost_scale: float = 0.05
    auction_max_iters: int = 12
    # 正式合同路径默认运行实际开/闭环求解器；演示脚本可显式开启快速近似。
    use_fast_blue: bool = False
    comm_radius_m: float = 8000.0
    coalition_damage_rate: float = 0.85
    coalition_red_target_value: float = 1.0
    coalition_transfer_cost_per_km: float = 0.012
    intent_intercept_dist_m: float = 2500.0
    intent_encircle_dist_m: float = 4500.0
    intent_speed_ref_mps: float = 2.0
    encircle_formation_radius_m: float = 800.0
    encircle_alpha: float = 0.35
    encircle_beta_time: float = 0.08
    encircle_spread_w: float = 0.60
    pursuit_closure_w: float = 1.20
    pursuit_dist_w: float = 0.15
    intercept_approach_w: float = 1.50
    lyap_gain: float = 0.8
    hji_grid_n: int = 16
    hji_iters: int = 12
    enable_intent_differential: bool = True
    enable_intent_consensus: bool = True
    hji_v_max: float = 5.0
    intent_shield_w: float = 1.0
    alm_shield_w: float = 0.25
    alm_rho: float = 4.0
    action_switch_closed_loop_frac: float = 0.55
    action_switch_red_motion_lo: float = 0.05
    action_switch_red_motion_hi: float = 0.25
    action_switch_hysteresis: float = 0.03
    open_loop_newton_iters: int = 12
    open_loop_alm_outer_iters: int = 5
    open_loop_newton_tol: float = 1e-5
    # ≤4 星用完整联合 Newton；更大队伍默认按任务联盟分块，避免有限差分爆炸。
    open_loop_full_newton_max_agents: int = 4
    open_loop_newton_block_size: int = 2
    open_loop_block_newton_iters: int = 2
    open_loop_block_alm_outer_iters: int = 1
    open_loop_safe_distance_m: float = 500.0
    open_loop_track_w: float = 1.0
    open_loop_control_w: float = 0.08
    open_loop_red_clearance_w: float = 0.15
    open_loop_intent_w: float = 0.5
    # 0 表示不按队伍规模自动降级；需要快速演示时显式设为正整数。
    open_loop_fast_team_threshold: int = 0
    admm_plan_horizon: int = 5  # 有限时域 CW-LQ/ADMM 滚动规划步数
    enforce_comm_connectivity: bool = True
    comm_radius_max_m: float = 50000.0
    comm_radius_expand_factor: float = 1.35
    orbit_perturbation_max_m: float = 200.0  # 初始位置扰动上限 (m)
    orbit_perturbation_max_mps: float = 0.15  # 初始速度扰动上限 (m/s)
    orbit_perturbation_budget_m: float = 500.0  # 集群扰动总和阈值 (m)
    enable_orbit_perturbation: bool = True
    intent_critical_hji_weight: float = 0.45
    intent_critical_dist_weight: float = 0.35
    intent_critical_closure_weight: float = 0.20
    hji_evader_u_max_mps2: float = 0.45
    pursuit_risk_w: float = 0.35
    pursuit_risk_w: float = 0.35
    admm_max_iter: int = 15
    admm_ilqr_iters: int = 2
    admm_rho: float = 2.5
    admm_th: float = 1e-2
    # 默认初始蓝方编队最近间距约 293 m；290 m 保证首个滚动步具有可行解。
    admm_safe_distance_m: float = 290.0
    admm_comm_full_graph: bool = True
    admm_state_track_w: float = 1.0
    admm_velocity_track_w: float = 0.05
    admm_control_effort_w: float = 0.08
    admm_scp_step: float = 0.65
    admm_min_control_mps: float = 0.0
    admm_fallback_to_open_loop: bool = True
    max_impulse_mps: float = 0.15       # 单步最大 Δv (m/s), 默认 max_accel*dt_ctrl
    max_total_speed_mps: float = 10.0
    burn_rate_mps_per_sec: float = 0.01
    boundary_margin_m: float = 5000.0
    safety_distance_m: float = 800.0
    capture_distance_m: float = 100.0
    field_radius_m: float = 50000.0
    blue_policy_mode: str = "team"

    @property
    def n(self) -> float:
        """参考轨道角速度 rad/s"""
        return np.sqrt(self.mu / self.ref_a ** 3)

    @property
    def dt(self) -> float:
        return self.dt_ctrl

    @property
    def time_limit_sec(self) -> float:
        return self.max_steps * self.dt_ctrl
