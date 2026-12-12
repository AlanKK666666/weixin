"""偏好联盟博弈精化：联盟价值、势函数与成对交换。

========================================================================
联盟价值（偏好联盟特性）
========================================================================
  V_j(S) = Σ_{i∈S} u_ij - λ · σ_T(S) / T_ref
其中 σ_T 为联盟成员到达时间的标准差，体现"同步到达/协同"偏好。
成员有 inf（预算内不可达）时，用 t_cap 截断后再算标准差，避免 nan。
整体势函数 Φ(π) = Σ_j V_j(S_j)。

========================================================================
收敛性
========================================================================
容量固定，联盟切换动作取为成对交换：a∈S_j 与 b∈S_k 互换。
只接受使 Φ 严格增大（> tol）的交换，这等价于以 Φ 为共同收益的博弈
（identical-interest game），它是精确势博弈，Φ 即势函数。
划分总数有限（4/3/3 时为 4200），每次接受交换 Φ 严格上升、不会回到旧划分，
故有限步内终止，终点是"交换稳定划分"（任何单次成对交换都不能提高 Φ）。
注意：这是团队意义上的稳定，不保证每个成员按各自边际贡献也满意。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np


@dataclass
class CoalitionConfig:
    sync_weight: float = 0.3   # λ：到达时间同步性权重
    max_iters: int = 200
    tol: float = 1e-9


class CoalitionValue:
    """联盟价值 V_j(S) 与势函数 Φ，带缓存（同一联盟会被反复评估，穷举时尤其明显）。"""

    def __init__(
        self, utility: np.ndarray, arrival_time: np.ndarray,
        sync_weight: float, t_ref: float, t_cap: float,
    ) -> None:
        self.utility = utility
        self.arrival_time = arrival_time
        self.sync_weight = sync_weight
        self.t_ref = t_ref
        self.t_cap = t_cap
        self._cache: dict[tuple[int, frozenset[int]], float] = {}

    def value(self, scene: int, members: Iterable[int]) -> float:
        key = (scene, frozenset(members))
        if key in self._cache:
            return self._cache[key]
        idx = sorted(key[1])
        total = float(self.utility[idx, scene].sum()) if idx else 0.0
        if len(idx) > 1:
            t = np.minimum(self.arrival_time[idx, scene], self.t_cap)
            total -= self.sync_weight * float(np.std(t)) / self.t_ref
        self._cache[key] = total
        return total

    def potential(self, partition: Sequence[Iterable[int]]) -> float:
        return sum(self.value(j, part) for j, part in enumerate(partition))


@dataclass
class SwapStep:
    iteration: int
    agent_a: int
    agent_b: int
    scene_a: int
    scene_b: int
    potential: float


@dataclass
class CoalitionResult:
    partition: list[list[int]]
    potential_trace: list[float]          # 下标 0 为初始划分的 Φ
    swaps: list[SwapStep] = field(default_factory=list)
    converged: bool = False


def refine_by_swaps(
    partition: Sequence[Sequence[int]], cv: CoalitionValue, cfg: CoalitionConfig | None = None
) -> CoalitionResult:
    """最佳改进式成对交换，直到没有能使 Φ 严格增大的交换。"""
    cfg = cfg or CoalitionConfig()
    parts = [set(p) for p in partition]
    m = len(parts)
    trace = [cv.potential(parts)]
    swaps: list[SwapStep] = []
    converged = False
    for it in range(1, cfg.max_iters + 1):
        base = [cv.value(j, parts[j]) for j in range(m)]
        best: tuple[float, int, int, int, int] | None = None
        for j in range(m):
            for k in range(j + 1, m):
                for a in sorted(parts[j]):
                    for b in sorted(parts[k]):
                        new_j = (parts[j] - {a}) | {b}
                        new_k = (parts[k] - {b}) | {a}
                        delta = cv.value(j, new_j) + cv.value(k, new_k) - base[j] - base[k]
                        if delta > cfg.tol and (best is None or delta > best[0]):
                            best = (delta, j, k, a, b)
        if best is None:
            converged = True
            break
        _, j, k, a, b = best
        parts[j] = (parts[j] - {a}) | {b}
        parts[k] = (parts[k] - {b}) | {a}
        trace.append(cv.potential(parts))
        swaps.append(SwapStep(it, a, b, j, k, trace[-1]))
    return CoalitionResult([sorted(p) for p in parts], trace, swaps, converged)
