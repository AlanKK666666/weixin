"""Primary constrained solver for separable red tracking problems.

Independent from ``independent_quadratic_audit``: the quadratic is extracted
from the primary's own rollout (linear superposition of unit impulses through
``GameProblem.rollout_all``) with its own weights, verified against
``OpenLoopNashSolver._player_cost``, and solved by accelerated projected
gradient onto the exact admissible set followed by a primal-dual Newton polish
on the identified active set.  No post-solve clipping is used to obtain
feasibility.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


def extract_player_quadratic(solver, craft_id: str) -> Tuple[np.ndarray, np.ndarray, float, dict]:
    """Return (H, g0, c) with J(u) = 0.5 u'Hu + g0'u + c for player ``craft_id``.

    Built from rollout superposition (exact for linear dynamics) and the
    primary's weights; consistency against ``_player_cost`` is reported.
    """
    game = solver.game
    p = game.player(craft_id)
    Hn = int(game.horizon)
    n = 3 * Hn
    zero = {cid: np.zeros((Hn, 3)) for cid in game.ids}
    base = game.rollout_all(zero)[craft_id]  # (H+1, 6)
    cols = np.zeros((6 * Hn, n))
    for j in range(n):
        seq = {cid: np.zeros((Hn, 3)) for cid in game.ids}
        seq[craft_id].reshape(-1)[j] = 1.0
        pred = game.rollout_all(seq)[craft_id]
        cols[:, j] = (pred[1:] - base[1:]).reshape(-1)
    pos_scale = max(500.0, 4.0 * float(game.safety_distance))
    vel_scale = max(1.0, float(p.max_impulse) / max(game.dt, 1.0))
    ctrl_scale = max(float(p.max_impulse), 1.0e-6)
    ref = game.references.get(craft_id)
    w = np.zeros(6 * Hn)
    target = np.zeros(6 * Hn)
    for step in range(1, Hn + 1):
        if ref is not None and len(ref) > step:
            r = ref[min(step, len(ref) - 1)]
            target[6 * (step - 1): 6 * step] = r
            w[6 * (step - 1): 6 * (step - 1) + 3] = float(p.track_w) / pos_scale**2
            from orbital_game.action_layer.tgo_velocity_scale import player_velocity_track_w
            w[6 * (step - 1) + 3: 6 * step] = float(player_velocity_track_w(game, p)) / vel_scale**2
    e0 = base[1:].reshape(-1) - target
    Wc = cols * w[:, None]
    H = 2.0 * (cols.T @ Wc) + 2.0 * float(game.control_effort_w) / ctrl_scale**2 * np.eye(n)
    g0 = 2.0 * (Wc.T @ e0)
    c = float(e0 @ (w * e0))

    # Consistency with the primary's scalar cost (rejects non-quadratic terms).
    rng = np.random.default_rng(7)
    cap = max(min(float(p.max_impulse), float(p.fuel)), 1e-9)
    worst = 0.0
    for _ in range(3):
        u = rng.normal(size=n) * cap * 0.5
        seq = {cid: np.zeros((Hn, 3)) for cid in game.ids}
        seq[craft_id] = u.reshape(Hn, 3)
        preds = game.rollout_all(seq)
        j_true = float(solver._player_cost(craft_id, seq, preds))
        j_q = float(0.5 * u @ H @ u + g0 @ u + c)
        worst = max(worst, abs(j_true - j_q) / (1.0 + abs(j_true)))
    return H, g0, c, {"quadratic_consistency_rel": worst}


def project_admissible(u: np.ndarray, cap: float, fuel: float, horizon: int) -> np.ndarray:
    """Exact Euclidean projection onto {||u_k|| <= cap, sum_k ||u_k|| <= fuel}."""
    seq = np.asarray(u, dtype=float).reshape(horizon, 3).copy()
    r = np.linalg.norm(seq, axis=1)
    s = np.minimum(r, cap)
    if float(np.sum(s)) > fuel:
        lo, hi = 0.0, float(np.max(r))
        for _ in range(200):
            tau = 0.5 * (lo + hi)
            if float(np.sum(np.clip(r - tau, 0.0, cap))) > fuel:
                lo = tau
            else:
                hi = tau
        s = np.clip(r - hi, 0.0, cap)
    out = np.zeros_like(seq)
    for k in range(horizon):
        if r[k] > 1e-300:
            out[k] = seq[k] * (s[k] / r[k])
    return out.reshape(-1)


def _fista(H, g0, cap, fuel, horizon, x0, iters=20000, tol=1e-14):
    L = float(np.max(np.linalg.eigvalsh(H)))
    mu = float(max(np.min(np.linalg.eigvalsh(H)), 0.0))
    x = project_admissible(x0, cap, fuel, horizon)
    y = x.copy()
    q = mu / L if L > 0 else 0.0
    beta = (1 - np.sqrt(q)) / (1 + np.sqrt(q)) if q > 0 else None
    t = 1.0
    for it in range(iters):
        grad = H @ y + g0
        x_new = project_admissible(y - grad / L, cap, fuel, horizon)
        if beta is not None:
            y = x_new + beta * (x_new - x)
        else:
            t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
            y = x_new + (t - 1) / t_new * (x_new - x)
            t = t_new
        if float(np.linalg.norm(x_new - x)) <= tol * max(1.0, cap):
            x = x_new
            return x, it + 1
        x = x_new
    return x, iters


def _newton_polish(H, g0, cap, fuel, horizon, x):
    """Primal-dual Newton on the active set identified by FISTA."""
    seq = x.reshape(horizon, 3)
    norms = np.linalg.norm(seq, axis=1)
    zero = [k for k in range(horizon) if norms[k] <= 1e-10 * max(cap, 1e-12)]
    sat = [k for k in range(horizon) if k not in zero and norms[k] >= cap * (1 - 1e-7)]
    free = [k for k in range(horizon) if k not in zero and k not in sat]
    fuel_act = float(np.sum(norms)) >= fuel * (1 - 1e-7) and fuel > 0
    nz = [k for k in range(horizon) if k not in zero]
    if not nz:
        return x, {"polish": "all_zero"}
    idx = np.concatenate([np.arange(3 * k, 3 * k + 3) for k in nz])
    Hr = H[np.ix_(idx, idx)]
    gr = g0[idx]
    u = x[idx].copy()
    m_s = len(sat)
    m = m_s + (1 if fuel_act else 0)
    lam = np.zeros(m)
    pos = {k: i for i, k in enumerate(nz)}

    def cons(u):
        vals = []
        jac = []
        for k in sat:
            i = pos[k]
            uk = u[3 * i: 3 * i + 3]
            vals.append(0.5 * (uk @ uk - cap * cap))
            j = np.zeros_like(u); j[3 * i: 3 * i + 3] = uk
            jac.append(j)
        if fuel_act:
            total = 0.0
            j = np.zeros_like(u)
            for k in nz:
                i = pos[k]
                uk = u[3 * i: 3 * i + 3]
                nk = float(np.linalg.norm(uk))
                total += nk
                j[3 * i: 3 * i + 3] = uk / max(nk, 1e-300)
            vals.append(total - fuel)
            jac.append(j)
        return np.asarray(vals), (np.vstack(jac) if jac else np.zeros((0, len(u))))

    for it in range(60):
        cval, J = cons(u)
        grad = Hr @ u + gr
        # Hessian of Lagrangian
        HL = Hr.copy()
        for a, k in enumerate(sat):
            i = pos[k]
            HL[3 * i: 3 * i + 3, 3 * i: 3 * i + 3] += lam[a] * np.eye(3)
        if fuel_act:
            nu = lam[-1]
            for k in nz:
                i = pos[k]
                uk = u[3 * i: 3 * i + 3]
                nk = float(np.linalg.norm(uk))
                HL[3 * i: 3 * i + 3, 3 * i: 3 * i + 3] += nu * (np.eye(3) - np.outer(uk, uk) / nk**2) / nk
        r1 = grad + (J.T @ lam if m else 0.0)
        K = np.block([[HL, J.T], [J, np.zeros((m, m))]]) if m else HL
        rhs = -np.concatenate([r1, cval]) if m else -r1
        try:
            step = np.linalg.solve(K, rhs)
        except np.linalg.LinAlgError:
            break
        u = u + step[: len(u)]
        if m:
            lam = lam + step[len(u):]
        if float(np.linalg.norm(step)) <= 1e-15 * max(1.0, cap):
            break
    out = np.zeros_like(x)
    out[idx] = u
    ok_mult = bool(np.all(lam >= -1e-9)) if m else True
    feasible = all(np.linalg.norm(out[3 * k: 3 * k + 3]) <= cap * (1 + 1e-12) for k in range(horizon))
    feasible = feasible and float(np.sum(np.linalg.norm(out.reshape(horizon, 3), axis=1))) <= fuel * (1 + 1e-12) + 1e-15
    if not (ok_mult and feasible):
        return x, {"polish": "rejected", "multipliers": lam.tolist()}
    return out, {"polish": "newton", "active_sat": sat, "zero": zero, "fuel_active": bool(fuel_act),
                 "multipliers": lam.tolist()}


def solve_primary_separable(solver) -> Tuple[bool, Dict[str, np.ndarray], dict]:
    game = solver.game
    Hn = int(game.horizon)
    out: Dict[str, np.ndarray] = {}
    info: Dict[str, dict] = {}
    ok_all = True
    seed = game.unpack_controls(solver._seed())
    for cid in game.ids:
        p = game.player(cid)
        H, g0, c, cons = extract_player_quadratic(solver, cid)
        cap = max(0.0, min(float(p.max_impulse), float(p.fuel)))
        fuel = max(0.0, float(p.fuel))
        if cons["quadratic_consistency_rel"] > 1e-10:
            ok_all = False
            info[cid] = {"reason": "primary_cost_not_quadratic", **cons}
            out[cid] = np.asarray(seed[cid], dtype=float).copy()
            continue
        x0 = np.asarray(seed[cid], dtype=float).reshape(-1)
        x, iters = _fista(H, g0, cap, fuel, Hn, x0)
        x, pol = _newton_polish(H, g0, cap, fuel, Hn, x)
        # Natural (projected fixed-point) residual: zero iff KKT for convex QP.
        L = float(np.max(np.linalg.eigvalsh(H)))
        grad = H @ x + g0
        nat = L * float(np.linalg.norm(x - project_admissible(x - grad / L, cap, fuel, Hn)))
        nat_tol = 1e-8 * (1.0 + float(np.linalg.norm(g0)))
        feas = bool(
            all(np.linalg.norm(x[3 * k: 3 * k + 3]) <= cap * (1 + 1e-12) for k in range(Hn))
            and float(np.sum(np.linalg.norm(x.reshape(Hn, 3), axis=1))) <= fuel * (1 + 1e-12) + 1e-15
        )
        player_ok = bool(feas and nat <= nat_tol)
        ok_all = ok_all and player_ok
        out[cid] = x.reshape(Hn, 3)
        info[cid] = {"fista_iters": iters, **pol, **cons,
                     "natural_residual": nat, "natural_residual_tol": nat_tol,
                     "feasible": feas, "certified": player_ok,
                     "cost_full": float(0.5 * x @ H @ x + g0 @ x + c)}
    return ok_all, out, {"method": "primary_rollout_qp_fista_newton_v1",
                         "certificate": "natural_residual_v1", "per_player": info}


__all__ = ["extract_player_quadratic", "project_admissible", "solve_primary_separable"]
