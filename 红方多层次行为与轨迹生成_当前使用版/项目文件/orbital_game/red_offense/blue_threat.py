"""Deterministic midterm threat proxies, not orbital reachability proofs."""
from itertools import permutations
import numpy as np


def physical_key(craft):
    return (*craft.position.tolist(), *craft.velocity.tolist(), float(craft.fuel), craft.craft_id)


def select_blue_targets(attackers, defenders, hvt, mode, radius, lateral, spacing):
    """Return disjoint top-threat coverage with minimum reference travel cost."""
    attackers = [c for c in attackers if c.alive and c.fuel > 1e-12]
    defenders = sorted((c for c in defenders if c.alive and c.fuel > 1e-12), key=physical_key)
    candidates = []
    for red in attackers:
        r, v = red.position - hvt.position, red.velocity - hvt.velocity
        d, vv = float(np.linalg.norm(r)), float(v @ v)
        rv = float(r @ v)
        closure = -rv / d if d > 0 else 0.
        t_cpa = max(0., -rv / vv) if vv > 0 else 0.
        d_cpa = float(np.linalg.norm(r + t_cpa * v))
        enter = None
        c = float(r @ r - radius**2)
        if c <= 0:
            enter = 0.
        elif vv > 0 and rv < 0:
            disc = rv * rv - vv * c
            if disc >= 0:
                # Stable smaller quadratic root, including tangent approaches.
                enter = c / (-rv + np.sqrt(disc))
        rank = ((d, -closure) if mode == 'path_block' else
                (0, enter) if enter is not None else (1, d_cpa, t_cpa, d))
        candidates.append((rank, physical_key(red), red, {
            'target_id': red.craft_id, 'distance_m': d, 'closing_speed_mps': closure,
            'entry_time_s': enter, 'closest_approach_m': d_cpa, 'closest_approach_time_s': t_cpa}))
    candidates.sort(key=lambda item: (item[0], item[1]))
    diagnostic = {'method': 'midterm_threat_v1', 'model': 'distance/constant-relative-velocity proxy',
                  'ranked_candidates': [c[3] for c in candidates]}
    if not candidates or not defenders:
        return {}, {}, diagnostic
    targets = [c[2] for c in candidates[:len(defenders)]]
    # The specified B/C groups have two defenders. Repeat only if targets run out.
    selected = [targets[i % len(targets)] for i in range(len(defenders))]

    def reference(index, red):
        if mode == 'path_block':
            return red.position + .65 * (hvt.position - red.position) + lateral * (
                index - .5 * (len(defenders) - 1)) * spacing
        return red.position + 20. * red.velocity

    best = min(permutations(selected), key=lambda order: (
        sum(float(np.sum((reference(i, red) - defenders[i].position)**2)) for i, red in enumerate(order)),
        tuple(physical_key(red) for red in order)))
    assignment = {blue.craft_id: red for blue, red in zip(defenders, best)}
    slots = {blue.craft_id: i - .5 * (len(defenders) - 1) for i, blue in enumerate(defenders)}
    return assignment, slots, diagnostic
