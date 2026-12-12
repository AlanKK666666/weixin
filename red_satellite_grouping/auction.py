"""CBBA 风格的一致性拍卖（同步迭代）。

========================================================================
机制
========================================================================
- 每颗红星是一个 agent，每个场景有 c_j 个槽位，agent 最多赢一个场景。
- 每个 agent 维护本地视图 view: {agent -> Claim(scene, bid, ts)}。
- 每轮：(a) 竞标：未分配 agent 选"按本地视图能进入该场景前 c_j 名"的最高出价场景；
        (b) 一致性：按通信拓扑与邻居合并视图，同一 agent 取时间戳最新的声明；
        (c) 释放：若自己的声明在合并后的视图里不在所在场景前 c_j 名，写入带新时间戳的
            "释放"声明（scene=None），下一轮重新竞标。
- 平局（出价相同）按 agent 编号小者优先，保证确定性。

关于"赢家集合"的实现取舍：
  视图中保存全部声明，赢家集合由视图确定性算出（每场景取出价最高的 c_j 个）。
  这样不需要给"被他人挤出"的声明另写时间戳，视图合并是单调的，收敛性好分析。

出价 b_ij = 个体效用 u_ij。
  联盟同步项 σ_T 依赖整个联盟，无法在单 agent 层面分解，
  所以放在后续联盟博弈精化阶段处理，这里不做边际近似。

收敛性（非严格证明）：
  出价静态，某场景"被更优声明占满"的压力不会下降，因为挤出别人的更优声明
  只会被更更优的声明替换；且 Σc_j = N，总存在可进入的场景。因此有限轮后收敛。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

TOPOLOGIES = ("full", "ring")


@dataclass
class AuctionConfig:
    topology: str = "full"   # "full" 全连接 / "ring" 环形
    max_rounds: int = 60


@dataclass(frozen=True)
class Claim:
    """agent 对场景的声明；scene=None 表示"已释放/未分配"。ts 为该 agent 自己的版本号。"""

    scene: int | None
    bid: float
    ts: int


@dataclass
class AuctionRound:
    """每轮结束时的状态，用于画收敛图。"""

    round_index: int
    n_assigned: int
    n_disagreements: int
    consistent: bool
    assignment: list[int | None]


@dataclass
class AuctionResult:
    partition: list[list[int]]   # 场景 -> 红星下标列表
    assignment: list[int]        # 红星下标 -> 场景下标
    converged: bool
    topology: str
    rounds: list[AuctionRound] = field(default_factory=list)


View = dict[int, Claim]


def build_neighbors(n_agents: int, topology: str) -> list[list[int]]:
    """通信拓扑的邻接表。"""
    if topology == "full":
        return [[k for k in range(n_agents) if k != i] for i in range(n_agents)]
    if topology == "ring":
        return [sorted({(i - 1) % n_agents, (i + 1) % n_agents} - {i}) for i in range(n_agents)]
    raise ValueError(f"未知拓扑 {topology!r}，应为 {TOPOLOGIES}")


def _winners(view: View, capacities: list[int]) -> set[int]:
    """由视图算出各场景前 c_j 名声明者（出价降序，平局编号升序）。"""
    winners: set[int] = set()
    for j, cap in enumerate(capacities):
        claims = sorted(
            ((a, c) for a, c in view.items() if c.scene == j), key=lambda ac: (-ac[1].bid, ac[0])
        )
        winners.update(a for a, _ in claims[:cap])
    return winners


def _select_scene(
    me: int, view: View, utility: np.ndarray, capacities: list[int]
) -> tuple[int, float] | None:
    """选"出价最高且能进入前 c_j 名"的场景；同分取编号小的场景。"""
    best: tuple[int, float] | None = None
    for j, cap in enumerate(capacities):
        bid = float(utility[me, j])
        better = sum(
            1 for a, c in view.items()
            if a != me and c.scene == j and (-c.bid, a) < (-bid, me)
        )
        if better < cap and (best is None or bid > best[1]):
            best = (j, bid)
    return best


def _merge_views(old: list[View], neighbors: list[list[int]]) -> list[View]:
    """一致性阶段：与邻居合并视图，同一 agent 取 ts 最大的声明。"""
    merged: list[View] = []
    for me, nbrs in enumerate(neighbors):
        view = dict(old[me])
        for k in nbrs:
            for a, claim in old[k].items():
                if a not in view or claim.ts > view[a].ts:
                    view[a] = claim
        merged.append(view)
    return merged


def _count_disagreements(views: list[View], n: int) -> int:
    """各 agent 视图中与"该 agent 自己的声明"不一致的条目数。"""
    return sum(1 for v in views for a in range(n) if v.get(a) != views[a].get(a))


def _repair(assignment: list[int], utility: np.ndarray, capacities: list[int]) -> None:
    """未收敛时的兜底：把未分配 agent 按效用贪心放进剩余槽位。"""
    left = list(capacities)
    for s in assignment:
        if s >= 0:
            left[s] -= 1
    pending = [a for a, s in enumerate(assignment) if s < 0]
    pairs = sorted((-utility[a, j], a, j) for a in pending for j in range(len(capacities)))
    for _, a, j in pairs:
        if assignment[a] < 0 and left[j] > 0:
            assignment[a] = j
            left[j] -= 1


def run_auction(
    utility: np.ndarray, capacities: list[int], config: AuctionConfig | None = None
) -> AuctionResult:
    """在效用矩阵上运行一致性拍卖。要求容量之和等于 agent 数。"""
    cfg = config or AuctionConfig()
    n, m = utility.shape
    if sum(capacities) != n or len(capacities) != m:
        raise ValueError("容量之和必须等于红星数，且场景数与效用矩阵列数一致")
    neighbors = build_neighbors(n, cfg.topology)
    views: list[View] = [{} for _ in range(n)]
    version = [0] * n
    rounds: list[AuctionRound] = []
    converged = False

    for r in range(1, cfg.max_rounds + 1):
        # (a) 竞标：只改自己的声明
        for me in range(n):
            own = views[me].get(me)
            if own is None or own.scene is None:
                choice = _select_scene(me, views[me], utility, capacities)
                if choice is not None:
                    version[me] += 1
                    views[me][me] = Claim(choice[0], choice[1], version[me])
        # (b) 一致性合并
        views = _merge_views(views, neighbors)
        # (c) 被挤出者释放
        for me in range(n):
            own = views[me].get(me)
            if own is not None and own.scene is not None and me not in _winners(views[me], capacities):
                version[me] += 1
                views[me][me] = Claim(None, own.bid, version[me])

        own_scene = [v[a].scene if a in v else None for a, v in enumerate(views)]
        all_assigned = all(s is not None for s in own_scene)
        consistent = all(v == views[0] for v in views[1:])
        rounds.append(AuctionRound(
            r, sum(s is not None for s in own_scene),
            _count_disagreements(views, n), consistent and all_assigned, own_scene,
        ))
        if consistent and all_assigned:
            converged = True
            break

    assignment = [-1] * n
    if converged:
        assignment = [int(views[0][a].scene) for a in range(n)]
    else:
        for a in _winners(views[0], capacities):
            assignment[a] = int(views[0][a].scene)
        _repair(assignment, utility, capacities)
    partition: list[list[int]] = [[] for _ in range(m)]
    for a, s in enumerate(assignment):
        partition[s].append(a)
    return AuctionResult(partition, assignment, converged, cfg.topology, rounds)
