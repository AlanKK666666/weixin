"""Strong classical combinatorial & game-theoretic baselines for 10v10 orbital grouping.

Includes:
- DA (Single-Start): Iterative Balanced-Preference Coalition Game.
- DA-Best5 (Multi-Start Oracle): 5-restart Coalition Game + pairwise swap refinement
  serving as a near-global-optimum benchmark.
- Simulated Annealing (SA): Metaheuristic combinatorial optimizer.
- Greedy Marginal: Sequential max-marginal-potential heuristic.
- Random: Uniform valid baseline.
- nash_polish: Lightweight 1-pass unilateral + swap refinement.
"""

from __future__ import annotations

import numpy as np

from .potential_game import OrbitalPotentialGame


def random_valid(game: OrbitalPotentialGame, rng: np.random.Generator) -> np.ndarray:
    a = np.zeros(game.N, dtype=np.int64)
    for i in range(game.N):
        a[i] = int(rng.choice(np.where(game.valid_mask[i])[0]))
    return a


def greedy_marginal(game: OrbitalPotentialGame) -> np.ndarray:
    a = np.full(game.N, -1, dtype=np.int64)
    reach_cnt = game.reachable.sum(axis=1)
    best_c = np.min(game.indiv_cost, axis=1)
    order = np.lexsort((best_c, reach_cnt))
    for i in order:
        best_j, best_phi = -1, -np.inf
        for j in np.where(game.valid_mask[i])[0]:
            a[i] = int(j)
            val = game.potential(a)
            if val > best_phi:
                best_phi = val
                best_j = int(j)
        a[i] = best_j
    return a


def nash_polish(
    game: OrbitalPotentialGame,
    init_a: np.ndarray,
    max_passes: int = 3,
    allow_swaps: bool = True,
    tol: float = 1e-6,
) -> tuple[np.ndarray, int]:
    """Fast local Nash-stability + pairwise swap refinement."""
    a = init_a.copy()
    moves = 0
    for _ in range(max_passes):
        changed = False
        # Unilateral balanced-preference switches
        for i in range(game.N):
            cur = int(a[i])
            best_j, best_g = cur, tol
            for j in np.where(game.valid_mask[i])[0]:
                if int(j) != cur:
                    g = game.switch_gain(a, i, int(j))
                    if g > best_g:
                        best_g = g
                        best_j = int(j)
            if best_j != cur:
                a[i] = best_j
                moves += 1
                changed = True
        # Pairwise cross-group swaps
        if allow_swaps and not changed:
            cur_phi = game.potential(a)
            for i in range(game.N):
                for k in range(i + 1, game.N):
                    ji, jk = int(a[i]), int(a[k])
                    if ji == jk:
                        continue
                    if not (game.valid_mask[i, jk] and game.valid_mask[k, ji]):
                        continue
                    a[i], a[k] = jk, ji
                    new_phi = game.potential(a)
                    if new_phi > cur_phi + tol:
                        cur_phi = new_phi
                        moves += 1
                        changed = True
                    else:
                        a[i], a[k] = ji, jk
        if not changed:
            break
    return a, moves


def da_single_start(
    game: OrbitalPotentialGame, rng: np.random.Generator
) -> np.ndarray:
    init_a = random_valid(game, rng)
    a, _ = nash_polish(game, init_a, max_passes=25, allow_swaps=False)
    return a


def da_multistart_oracle(
    game: OrbitalPotentialGame, rng: np.random.Generator, restarts: int = 5
) -> np.ndarray:
    """Near-global-optimum oracle: Greedy + (restarts-1) random restarts with full polish."""
    best_a = greedy_marginal(game)
    best_a, _ = nash_polish(game, best_a, max_passes=20, allow_swaps=True)
    best_phi = game.potential(best_a)
    for _ in range(restarts - 1):
        cand = random_valid(game, rng)
        cand, _ = nash_polish(game, cand, max_passes=20, allow_swaps=True)
        phi = game.potential(cand)
        if phi > best_phi:
            best_phi = phi
            best_a = cand
    return best_a


def simulated_annealing(
    game: OrbitalPotentialGame,
    rng: np.random.Generator,
    steps: int = 250,
    t_start: float = 1.5,
    t_end: float = 0.02,
) -> np.ndarray:
    """Simulated Annealing combinatorial baseline for 10v10 grouping."""
    a = random_valid(game, rng)
    cur_phi = game.potential(a)
    best_a, best_phi = a.copy(), cur_phi
    decay = (t_end / t_start) ** (1.0 / max(steps, 1))
    temp = t_start

    for _ in range(steps):
        i = int(rng.integers(0, game.N))
        valid_js = np.where(game.valid_mask[i])[0]
        if len(valid_js) <= 1:
            temp *= decay
            continue
        new_j = int(rng.choice(valid_js))
        old_j = int(a[i])
        if new_j == old_j:
            temp *= decay
            continue
        gain = game.switch_gain(a, i, new_j)
        if gain >= 0.0 or rng.random() < np.exp(gain / max(temp, 1e-6)):
            a[i] = new_j
            cur_phi += gain
            if cur_phi > best_phi:
                best_phi = cur_phi
                best_a = a.copy()
        temp *= decay
    return best_a
