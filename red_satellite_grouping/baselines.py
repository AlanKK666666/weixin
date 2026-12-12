"""基准算法：穷举最优与贪心。

穷举：枚举所有满足容量的划分，4/3/3 共 10!/(4!3!3!) = 4200 种，
直接取 Φ 最大者，用来衡量拍卖+联盟博弈的最优性差距。
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterator, Sequence

import numpy as np

from .coalition_game import CoalitionValue


@dataclass
class ExhaustiveResult:
    partition: list[list[int]]
    potential: float
    n_partitions: int


def _enumerate(remaining: tuple[int, ...], caps: Sequence[int], j: int) -> Iterator[list[list[int]]]:
    if j == len(caps) - 1:
        yield [list(remaining)]
        return
    for combo in combinations(remaining, caps[j]):
        rest = tuple(x for x in remaining if x not in combo)
        for tail in _enumerate(rest, caps, j + 1):
            yield [list(combo)] + tail


def exhaustive_optimum(cv: CoalitionValue, capacities: Sequence[int], n_agents: int) -> ExhaustiveResult:
    """穷举最优。Φ 并列时取先枚举到的划分（严格大于才替换），保证确定性。"""
    best: list[list[int]] | None = None
    best_phi = -np.inf
    count = 0
    for part in _enumerate(tuple(range(n_agents)), capacities, 0):
        count += 1
        phi = cv.potential(part)
        if phi > best_phi + 1e-12:
            best, best_phi = part, phi
    assert best is not None
    return ExhaustiveResult(best, float(best_phi), count)


def greedy_baseline(utility: np.ndarray, capacities: Sequence[int]) -> list[list[int]]:
    """贪心基线：按效用从大到小依次填槽（每颗红星只能入一个场景，场景满则跳过）。"""
    n, m = utility.shape
    order = sorted((-utility[i, j], i, j) for i in range(n) for j in range(m))
    left = list(capacities)
    assigned: dict[int, int] = {}
    for _, i, j in order:
        if i in assigned or left[j] == 0:
            continue
        assigned[i] = j
        left[j] -= 1
    partition: list[list[int]] = [[] for _ in range(m)]
    for i, j in sorted(assigned.items()):
        partition[j].append(i)
    return partition
