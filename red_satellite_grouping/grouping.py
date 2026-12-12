"""分组主入口：generate_grouping。

流程：状态 -> 时间最优代价 -> 个体效用 -> 一致性拍卖 -> 联盟博弈精化 -> 基准对比。
算法只使用红蓝状态数据和场景容量，不含任何红星编号的硬编码。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .auction import AuctionConfig, AuctionResult, run_auction
from .baselines import exhaustive_optimum, greedy_baseline
from .coalition_game import CoalitionConfig, CoalitionResult, CoalitionValue, refine_by_swaps
from .dynamics import ClohessyWiltshireModel, DynamicsConfig, DynamicsModel
from .models import BlueTarget, RedSatellite, SceneSpec
from .preference import PreferenceConfig, build_utility_table


@dataclass
class GroupingConfig:
    """全部算法配置的汇总。"""

    dynamics: DynamicsConfig = field(default_factory=DynamicsConfig)
    preference: PreferenceConfig = field(default_factory=PreferenceConfig)
    auction: AuctionConfig = field(default_factory=AuctionConfig)
    coalition: CoalitionConfig = field(default_factory=CoalitionConfig)
    run_baselines: bool = True


@dataclass
class BaselineComparison:
    """与穷举最优、贪心基线的对比。"""

    n_partitions: int
    optimal_partition: dict[str, list[str]]
    optimal_potential: float
    greedy_partition: dict[str, list[str]]
    greedy_potential: float
    final_potential: float
    gap_to_optimal: float        # Φ* - Φ_final，>=0
    greedy_gap: float            # Φ* - Φ_greedy
    same_as_optimal: bool


@dataclass
class GroupingResult:
    partition: dict[str, list[str]]            # 场景ID -> 红星ID 列表
    red_ids: list[str]
    scene_ids: list[str]
    utility: np.ndarray
    match: np.ndarray
    arrival_time: np.ndarray
    delta_v: np.ndarray
    auction: AuctionResult
    auction_partition: dict[str, list[str]]
    coalition: CoalitionResult
    potential_auction: float
    potential_final: float
    comparison: BaselineComparison | None = None

    def scene_of(self, red_id: str) -> str:
        for sid, ids in self.partition.items():
            if red_id in ids:
                return sid
        raise KeyError(red_id)


def _to_ids(partition: Sequence[Sequence[int]], scene_ids: list[str], red_ids: list[str]) -> dict[str, list[str]]:
    return {sid: [red_ids[i] for i in sorted(part)] for sid, part in zip(scene_ids, partition)}


def _validate(reds: Sequence[RedSatellite], targets: Sequence[BlueTarget], scenes: Sequence[SceneSpec]) -> None:
    if sum(s.capacity for s in scenes) != len(reds):
        raise ValueError("各场景容量之和必须等于红星数量")
    if len({r.sat_id for r in reds}) != len(reds):
        raise ValueError("红星 ID 重复")
    known = {t.target_id for t in targets}
    for s in scenes:
        if s.target_id not in known:
            raise ValueError(f"场景 {s.scene_id} 的目标 {s.target_id} 不存在")


def generate_grouping(
    reds: Sequence[RedSatellite], targets: Sequence[BlueTarget], scenes: Sequence[SceneSpec],
    config: GroupingConfig | None = None, dynamics: DynamicsModel | None = None,
) -> GroupingResult:
    """生成红方分组。

    场景容量和"场景—目标"对应关系是算法输入，所以单独作为 scenes 参数，
    不放进 config（避免和算法超参数混在一起）。
    """
    cfg = config or GroupingConfig()
    _validate(reds, targets, scenes)
    dyn = dynamics or ClohessyWiltshireModel(cfg.dynamics)
    by_id = {t.target_id: t for t in targets}
    scene_targets = [by_id[s.target_id] for s in scenes]
    scene_ids = [s.scene_id for s in scenes]
    caps = [s.capacity for s in scenes]

    table = build_utility_table(list(reds), scene_targets, scene_ids, dyn, cfg.preference)
    auction = run_auction(table.utility, caps, cfg.auction)
    cv = CoalitionValue(
        table.utility, table.arrival_time, cfg.coalition.sync_weight,
        cfg.preference.t_ref, cfg.dynamics.t_max,
    )
    phi_auction = cv.potential(auction.partition)
    game = refine_by_swaps(auction.partition, cv, cfg.coalition)
    phi_final = cv.potential(game.partition)

    comparison = None
    if cfg.run_baselines:
        opt = exhaustive_optimum(cv, caps, len(reds))
        greedy = greedy_baseline(table.utility, caps)
        g_phi = cv.potential(greedy)
        comparison = BaselineComparison(
            n_partitions=opt.n_partitions,
            optimal_partition=_to_ids(opt.partition, scene_ids, table.red_ids),
            optimal_potential=opt.potential,
            greedy_partition=_to_ids(greedy, scene_ids, table.red_ids),
            greedy_potential=g_phi,
            final_potential=phi_final,
            gap_to_optimal=opt.potential - phi_final,
            greedy_gap=opt.potential - g_phi,
            same_as_optimal=[set(p) for p in opt.partition] == [set(p) for p in game.partition],
        )
    return GroupingResult(
        partition=_to_ids(game.partition, scene_ids, table.red_ids),
        red_ids=table.red_ids, scene_ids=scene_ids,
        utility=table.utility, match=table.match,
        arrival_time=table.arrival_time, delta_v=table.delta_v,
        auction=auction, auction_partition=_to_ids(auction.partition, scene_ids, table.red_ids),
        coalition=game, potential_auction=phi_auction, potential_final=phi_final,
        comparison=comparison,
    )
