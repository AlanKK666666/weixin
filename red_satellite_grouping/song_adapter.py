"""与宋同学"红方多层次行为与轨迹生成"模块的数据适配层。

========================================================================
为什么需要这一层
========================================================================
宋同学的模块按 10v10 公共接口（见其 docs/midterm_external_interface_*.md）运行：
  - 红方 R01–R10、普通蓝方 B01–B07、高价值目标 H01–H03，行顺序固定；
  - 坐标 LVLH/RTN，位置 m、速度 m/s、燃料为累计 Δv 预算 (m/s)；
  - 场景码 A=1、B=2、C=3；目标分配矩阵 A_red 为 10×3（列对应 H01–H03）；
  - 三个子场景各用局部坐标系，场景文件见 orbital_game/scenarios/*.json。
本层把这些场景文件读入为本包的 Scenario，并把分组结果转换成他的公共帧
可直接使用的 scene_code / A_group（与 A_red 同形状）。

========================================================================
关键假设（需要与宋同学确认）
========================================================================
宋的三个场景文件各自使用局部坐标系，红方初始状态是分别写在三个文件里的。
分组算法要在"10 颗红星同时存在"的统一视角下比较"哪颗星更适合哪个场景"，
所以这里把 10 颗红星与 3 个高价值目标的初始状态当作同一任务坐标系下的状态使用：
三个场景的目标都落在原点附近 1 km 以内（H02 在原点，H01、H03 在沿迹方向 -650～-700 m），
红星都在沿迹方向 +1.9～+2.9 km 处，直接并置不会出现几何上的矛盾；
但这仍是我们的解释，不是他文档中的定义。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import numpy as np

from .dynamics import DynamicsConfig
from .grouping import GroupingConfig, GroupingResult
from .models import BlueDefender, BlueTarget, RedSatellite, SceneSpec, Scenario
from .preference import PreferenceConfig

# 三个场景文件、对应场景码与目标运动类型（宋文档 2.1–2.3 的行为定义）
SONG_SCENE_FILES: tuple[tuple[str, str, str, str, str], ...] = (
    # (场景ID, 场景名称, 文件名, 目标ID, 目标类型)
    ("A", "对向博弈", "three_scene_a_confront_4v3.json", "H01", "head_on"),
    ("B", "保持轨道", "three_scene_b_nominal_hold_3v2.json", "H02", "hold"),
    ("C", "同向追逃", "three_scene_c_pursuit_escape_3v2.json", "H03", "escape"),
)
SCENE_CODE = {"A": 1, "B": 2, "C": 3}
TARGET_IDS = ("H01", "H02", "H03")

# 宋接口文档中的固定编组（R01–R04→H01，R05–R07→H02，R08–R10→H03），仅用于核对
SONG_FIXED_GROUPS: dict[str, list[str]] = {
    "A": ["R01", "R02", "R03", "R04"],
    "B": ["R05", "R06", "R07"],
    "C": ["R08", "R09", "R10"],
}


@dataclass(frozen=True)
class SongPool:
    """宋场景文件读入后的结果：场景 + 每颗红星在其原场景文件中的出处（用于核对）。"""

    scenario: Scenario
    origin: dict[str, str]  # 红星编号 -> 它在哪个场景文件里（A/B/C）


def default_scenario_dir() -> Path:
    """默认的场景文件目录：项目根目录下宋同学发来的文件夹。"""
    root = Path(__file__).resolve().parents[1]
    return (root / "红方多层次行为与轨迹生成_当前使用版" / "项目文件" / "orbital_game" / "scenarios")


def load_song_scenarios(scenario_dir: str | Path | None = None, order: Sequence[int] | None = None) -> SongPool:
    """读取宋的三个场景文件，把 10 颗红星合成一个待分组的红星池。

    order 为 0–9 的排列：第 k 个编号 R(k+1) 取自"按文件顺序排列的第 order[k] 颗红星"。
    默认不打乱。打乱仅用于检验算法不依赖编号顺序（见 tests）。
    """
    base = Path(scenario_dir) if scenario_dir else default_scenario_dir()
    states: list[tuple[str, tuple, tuple, float]] = []
    targets: list[BlueTarget] = []
    defenders: list[BlueDefender] = []
    scenes: list[SceneSpec] = []
    counts: dict[str, int] = {}
    for scene_id, name, filename, target_id, kind in SONG_SCENE_FILES:
        raw = json.loads((base / filename).read_text(encoding="utf-8"))
        roles = raw["roles"]
        counts[scene_id] = len(roles["attackers"])
        for a in roles["attackers"]:
            states.append((scene_id, tuple(a["position"]), tuple(a["velocity"]), float(a["fuel"])))
        h = roles["hvt"]
        targets.append(BlueTarget(target_id, tuple(h["position"]), tuple(h["velocity"]), float(h["fuel"]), kind))
        scenes.append(SceneSpec(scene_id, name, counts[scene_id], target_id))
        first_blue = 1 + sum(len(r["roles"]["defenders"]) for r in _peek_previous(base, scene_id))
        for k, d in enumerate(roles["defenders"]):
            defenders.append(BlueDefender(f"B{first_blue + k:02d}", scene_id, tuple(d["position"])))
    if order is None:
        order = list(range(len(states)))
    if sorted(order) != list(range(len(states))):
        raise ValueError("order 必须是 0..N-1 的排列")
    reds, origin = [], {}
    for k, src in enumerate(order):
        scene_id, pos, vel, fuel = states[src]
        sat_id = f"R{k + 1:02d}"
        reds.append(RedSatellite(sat_id, pos, vel, fuel))
        origin[sat_id] = scene_id
    return SongPool(Scenario(tuple(reds), tuple(targets), tuple(scenes), tuple(defenders)), origin)


def _peek_previous(base: Path, scene_id: str) -> list[dict]:
    """返回排在 scene_id 之前的场景文件内容，用于连续给普通蓝方编号 B01–B07。"""
    previous = []
    for sid, _, filename, _, _ in SONG_SCENE_FILES:
        if sid == scene_id:
            break
        previous.append(json.loads((base / filename).read_text(encoding="utf-8")))
    return previous


def song_grouping_config() -> GroupingConfig:
    """适配宋场景量级（千米、0.x m/s）的算法参数。

    几个量的来源（均可在联调时替换）：
      - 平均角速度 n=0.001108 rad/s，与宋 TaskLayerConfig.mean_motion 一致；
      - 持续加速度上限 0.01 m/s²，来自场景文件 limits.max_accel（单步脉冲 0.1 m/s / 10 s）；
      - 作用距离取 5 km，约为红星到目标初始距离（1.9–3.6 km）的量级；
      - 各场景匹配度的中心闭合速度，取该场景文档描述的典型相对速度量级：
        对向 ≈ 0.5 m/s（红星 0.25–0.45 m/s 与 H01 0.35 m/s 相向），
        保持 ≈ 0.25 m/s（红星缓慢逼近静止的 H02），
        追逐 ≈ −0.3 m/s（H03 逃逸速度 0.75 m/s 高于红星，红方闭合率为负）。
    这些数值是按场景量级设定的，并非从分组结果反推；敏感性见 docs。
    """
    return GroupingConfig(
        dynamics=DynamicsConfig(
            mean_motion=0.001108, t_min=60.0, t_max=3600.0, dt=10.0, max_accel=0.01,
        ),
        preference=PreferenceConfig(
            t_ref=600.0,
            rho_ref=5_000.0,
            v_still=0.02,
            kappa_sigma=0.5,
            head_on_vc=0.5, head_on_vc_scale=0.1,
            hold_speed_sigma=0.1, hold_vc=0.25, hold_vc_sigma=0.1,
            chase_vc=-0.3, chase_vc_sigma=0.15, behind_len=500.0,
        ),
    )


def to_frame_interface(result: GroupingResult) -> dict:
    """把分组结果转成宋公共帧可直接读取的形式（行顺序 R01–R10）。

    scene_code：长度 10，场景码 A=1、B=2、C=3，对应 X 的第 11 列；
    A_group：10×3 的 0/1 矩阵，列对应 H01–H03，每行恰有一个 1，
             形状与宋的 A_red 相同，可作为 A_red 的"分组先验"（本包不替他生成 A_red）。
    """
    red_ids = sorted(result.red_ids)
    scene_ids = result.scene_ids
    scene_code, a_group = [], []
    for rid in red_ids:
        sid = result.scene_of(rid)
        scene_code.append(SCENE_CODE[sid])
        a_group.append([1 if s == sid else 0 for s in scene_ids])
    return {
        "schema_version": "1.0",
        "red_ids": red_ids,
        "target_ids": list(TARGET_IDS),
        "scene_code": scene_code,
        "A_group": a_group,
        "groups": {f"scene_{sid}": ids for sid, ids in result.partition.items()},
    }


def origin_partition(pool: SongPool, result: GroupingResult) -> dict[str, list[str]]:
    """把结果换算为"每组里各红星的原始出处"的多重集合，用于打乱编号后核对。

    返回 {场景ID: 排序后的出处场景列表}。若分组等价于宋的固定编组，则每个场景的列表应只含自己。
    """
    return {sid: sorted(pool.origin[r] for r in ids) for sid, ids in result.partition.items()}


def with_state_noise(pool: SongPool, seed: int, pos_sigma: float, vel_sigma: float) -> SongPool:
    """给红星初值加高斯扰动（目标不变），用于稳健性统计。"""
    rng = np.random.default_rng(seed)
    reds = []
    for r in pool.scenario.reds:
        reds.append(replace(
            r,
            position=tuple(float(x) for x in np.asarray(r.position) + rng.normal(0, pos_sigma, 3)),
            velocity=tuple(float(x) for x in np.asarray(r.velocity) + rng.normal(0, vel_sigma, 3)),
        ))
    return SongPool(replace(pool.scenario, reds=tuple(reds)), pool.origin)
