"""个体特征函数、场景类型匹配度与个体效用。

========================================================================
设计思路
========================================================================
分组依据"红方初始状态"，所以用红星与目标的相对几何/运动特征刻画
"这颗红星更像哪种场景的攻击星"。三个场景的匹配度 m_j(i) ∈ [0,1]
都由平滑的高斯/sigmoid 函数连乘得到，不使用硬阈值，
这样参数可微调、结果对小扰动不突变。

特征符号（红星 i，目标 H）：
  ρ     = |r_H - r_i|                         距离
  v_c   = -ρ̇ = -(d·v_rel)/ρ ，d=r_H-r_i      闭合速度（正为接近）
  κ     = cos∠(v_i, v_H)                      速度航向对齐度，任一速度≈0 时置 0
  s     = (r_i - r_H)·û_H                     沿目标航向的位置，s<0 即红方在目标后方
匹配度公式见 match_degree，所有公式都是本项目自行定义，不是文献公式。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .dynamics import DynamicsModel
from .models import BlueTarget, RedSatellite


@dataclass
class PreferenceConfig:
    """偏好与效用的权重/形状参数。以下数值均为示例假设值，联调时替换。"""

    # 个体效用权重 u = w_time·exp(-T/t_ref) + w_match·m - w_fuel·Δv/Δv_budget
    w_time: float = 1.0
    w_match: float = 2.5
    w_fuel: float = 0.5
    t_ref: float = 2000.0             # 时间效用的特征时间 (s)
    infeasible_penalty: float = 3.0   # 预算内无法到达时的惩罚（替代时间/燃料项）
    # 公共因子
    rho_ref: float = 80_000.0         # 有效作用距离 (m)，超出后匹配度快速衰减
    v_still: float = 0.05             # 速度小于该值视作静止 (m/s)
    kappa_sigma: float = 0.5          # 航向对齐度高斯宽度
    # 场景A 对向：偏好 κ→-1 且闭合速度高
    head_on_vc: float = 8.0
    head_on_vc_scale: float = 3.0
    # 场景B 保持：目标近静止、中等闭合速度、κ 与目标运动无强对齐
    hold_speed_sigma: float = 1.0
    hold_vc: float = 5.0
    hold_vc_sigma: float = 3.0
    # 场景C 同向追逐：κ→+1、红在目标后方、闭合速度较低
    chase_vc: float = 3.0
    chase_vc_sigma: float = 3.0
    behind_len: float = 5_000.0       # "在目标后方"的 sigmoid 尺度 (m)


@dataclass(frozen=True)
class PairFeatures:
    """(红星, 目标) 对的特征。"""

    rho: float
    closing_speed: float
    kappa: float
    along_track: float     # (r_i - r_H)·û_H，负表示在目标后方；目标静止时为 0
    target_speed: float
    arrival_time: float
    delta_v: float


def _gauss(x: float, mu: float, sigma: float) -> float:
    return math.exp(-0.5 * ((x - mu) / sigma) ** 2)


def _sigmoid(x: float) -> float:
    # 用 tanh 形式，避免极端输入时 exp 溢出
    return 0.5 * (1.0 + math.tanh(0.5 * x))


def compute_features(
    red: RedSatellite, target: BlueTarget, arrival_time: float, delta_v: float,
    cfg: PreferenceConfig,
) -> PairFeatures:
    """计算 (红星, 目标) 对的几何/运动特征。"""
    r_i, v_i = np.asarray(red.position, float), np.asarray(red.velocity, float)
    r_h, v_h = np.asarray(target.position, float), np.asarray(target.velocity, float)
    d = r_h - r_i
    rho = float(np.linalg.norm(d))
    closing = -float(d @ (v_h - v_i)) / rho if rho > 1e-6 else 0.0
    s_i, s_h = float(np.linalg.norm(v_i)), float(np.linalg.norm(v_h))
    kappa = float(v_i @ v_h) / (s_i * s_h) if min(s_i, s_h) > cfg.v_still else 0.0
    along = float((r_i - r_h) @ (v_h / s_h)) if s_h > cfg.v_still else 0.0
    return PairFeatures(rho, closing, kappa, along, s_h, arrival_time, delta_v)


def match_degree(kind: str, f: PairFeatures, cfg: PreferenceConfig) -> float:
    """场景类型匹配度 m_j(i) ∈ [0,1]，由目标运动类型 kind 决定用哪个公式。

    公共距离因子 f_ρ = exp(-ρ²/(2ρ_ref²))：太远的目标无法及时拦截。
      对向 A：m = f_ρ · exp(-(κ+1)²/(2σ_κ²)) · sigmoid((v_c - v_hi)/s_v)
      保持 B：m = f_ρ · exp(-v_H²/(2σ_h²)) · exp(-(v_c-μ_b)²/(2σ_b²)) · (1-|κ|)
      追逐 C：m = f_ρ · exp(-(κ-1)²/(2σ_κ²)) · sigmoid(-s/L) · exp(-(v_c-μ_c)²/(2σ_c²))
    """
    range_factor = _gauss(f.rho, 0.0, cfg.rho_ref)
    if kind == "head_on":
        core = _gauss(f.kappa, -1.0, cfg.kappa_sigma) * _sigmoid(
            (f.closing_speed - cfg.head_on_vc) / cfg.head_on_vc_scale
        )
    elif kind == "hold":
        core = (
            _gauss(f.target_speed, 0.0, cfg.hold_speed_sigma)
            * _gauss(f.closing_speed, cfg.hold_vc, cfg.hold_vc_sigma)
            * (1.0 - abs(f.kappa))
        )
    elif kind == "escape":
        core = (
            _gauss(f.kappa, 1.0, cfg.kappa_sigma)
            * _sigmoid(-f.along_track / cfg.behind_len)
            * _gauss(f.closing_speed, cfg.chase_vc, cfg.chase_vc_sigma)
        )
    else:
        raise ValueError(f"未知目标类型: {kind}")
    return range_factor * core


def individual_utility(
    red: RedSatellite, f: PairFeatures, match: float, cfg: PreferenceConfig
) -> float:
    """个体效用 u_ij = w1·exp(-T/T_ref) + w2·m - w3·Δv/Δv_budget。

    预算内不可行（T=inf）时，时间/燃料项用固定惩罚代替，
    避免 exp(-inf)=0 后不可行与"很慢但可行"无法区分。
    """
    if not math.isfinite(f.arrival_time):
        return cfg.w_match * match - cfg.infeasible_penalty
    return (
        cfg.w_time * math.exp(-f.arrival_time / cfg.t_ref)
        + cfg.w_match * match
        - cfg.w_fuel * f.delta_v / red.fuel_dv
    )


@dataclass
class UtilityTable:
    """N 颗红星 × M 个场景的效用及中间量（行按红星顺序，列按场景顺序）。"""

    red_ids: list[str]
    scene_ids: list[str]
    utility: np.ndarray
    match: np.ndarray
    arrival_time: np.ndarray
    delta_v: np.ndarray
    features: list[list[PairFeatures]]


def build_utility_table(
    reds: list[RedSatellite], targets: list[BlueTarget], scene_ids: list[str],
    dynamics: DynamicsModel, cfg: PreferenceConfig,
) -> UtilityTable:
    """targets 必须与 scene_ids 一一对应（第 j 个目标属于第 j 个场景）。"""
    n, m = len(reds), len(targets)
    util, match = np.zeros((n, m)), np.zeros((n, m))
    times, dvs = np.zeros((n, m)), np.zeros((n, m))
    feats: list[list[PairFeatures]] = []
    for i, red in enumerate(reds):
        row: list[PairFeatures] = []
        for j, target in enumerate(targets):
            t_arr, dv = dynamics.min_time_cost(red, target)
            f = compute_features(red, target, t_arr, dv, cfg)
            match[i, j] = match_degree(target.kind, f, cfg)
            util[i, j] = individual_utility(red, f, match[i, j], cfg)
            times[i, j], dvs[i, j] = t_arr, dv
            row.append(f)
        feats.append(row)
    return UtilityTable([r.sat_id for r in reds], list(scene_ids), util, match, times, dvs, feats)
