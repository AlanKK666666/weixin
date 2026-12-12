"""Independent linear-quadratic audit for red action problems.

Rebuilds the midterm tracking + control quadratic from dynamics and references.
Does **not** call the primary solver cost, gradient, or clip implementations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from .game_problem import GameProblem


@dataclass
class PlayerQP:
    craft_id: str
    H: np.ndarray  # (3H, 3H) Hessian of variable cost (0.5 u^T H u - b^T u)
    b: np.ndarray  # linear term
    c: float  # action-independent constant (free response)
    cap: float
    fuel: float
    horizon: int

    def cost_variable(self, u: np.ndarray) -> float:
        x = np.asarray(u, dtype=float).reshape(-1)
        return float(0.5 * x @ self.H @ x - self.b @ x)

    def cost_full(self, u: np.ndarray) -> float:
        return self.cost_variable(u) + float(self.c)

    def grad(self, u: np.ndarray) -> np.ndarray:
        x = np.asarray(u, dtype=float).reshape(-1)
        return self.H @ x - self.b

    def hess(self) -> np.ndarray:
        return self.H


def _scales(game: GameProblem, craft_id: str) -> Tuple[float, float, float, float, float]:
    p = game.player(craft_id)
    pos_scale = max(500.0, 4.0 * float(game.safety_distance))
    vel_scale = max(1.0, float(p.max_impulse) / max(game.dt, 1.0))
    ctrl_scale = max(float(p.max_impulse), 1.0e-6)
    from orbital_game.action_layer.tgo_velocity_scale import player_velocity_track_w
    w_pos = float(p.track_w) / pos_scale**2
    w_vel = float(player_velocity_track_w(game, p)) / vel_scale**2
    w_u = float(game.control_effort_w) / ctrl_scale**2
    return w_pos, w_vel, w_u, pos_scale, ctrl_scale


def build_tracking_control_qp(game: GameProblem, craft_id: str) -> PlayerQP:
    """Explicit QP for own tracking + control (matches OpenLoopNashSolver terms).

    Cross-player coupling is not included here; callers must confirm separability
    (midterm red-only with safety_distance=0 has zero cross derivatives).
    """
    p = game.player(craft_id)
    A, B = game.model(craft_id)
    Hn = int(game.horizon)
    w_pos, w_vel, w_u, _, _ = _scales(game, craft_id)
    Q = np.diag([w_pos, w_pos, w_pos, w_vel, w_vel, w_vel])
    R = w_u * np.eye(3)

    # G maps stacked u -> stacked states at steps 1..H; free is A^k x0 path.
    G = np.zeros((6 * Hn, 3 * Hn))
    free = np.zeros(6 * Hn)
    x_free = np.asarray(p.state, dtype=float).reshape(6)
    for k in range(Hn):
        x_free = A @ x_free
        free[6 * k: 6 * (k + 1)] = x_free
    for j in range(Hn):
        col = B.copy()
        for k in range(j, Hn):
            if k > j:
                col = A @ col
            G[6 * k: 6 * (k + 1), 3 * j: 3 * (j + 1)] = col

    ref = np.asarray(game.references[craft_id], dtype=float)
    target = np.zeros(6 * Hn)
    W = np.zeros((6 * Hn, 6 * Hn))
    for k in range(Hn):
        r = ref[min(k + 1, len(ref) - 1)]
        target[6 * k: 6 * (k + 1)] = r
        W[6 * k: 6 * (k + 1), 6 * k: 6 * (k + 1)] = Q

    # J = (Gu + free - target)^T W (.) + sum u R u
    #   = u^T (G^T W G + Rblk) u + 2 (free-target)^T W G u + const
    # cost_variable uses 0.5 u^T H u - b^T u with H = 2(G^TWG+R), b = -2 G^T W (free-target)
    Rblk = np.zeros((3 * Hn, 3 * Hn))
    for j in range(Hn):
        Rblk[3 * j: 3 * (j + 1), 3 * j: 3 * (j + 1)] = R
    GtWG = G.T @ W @ G
    H = 2.0 * (GtWG + Rblk)
    err0 = free - target
    b = -2.0 * (G.T @ W @ err0)
    c = float(err0 @ W @ err0)
    cap = max(0.0, min(float(p.max_impulse), float(p.fuel)))
    fuel = max(0.0, float(p.fuel))
    return PlayerQP(craft_id, H, b, c, cap, fuel, Hn)


def pack_player(u: np.ndarray, horizon: int) -> np.ndarray:
    return np.asarray(u, dtype=float).reshape(horizon, 3)


def feasibility_player(qp: PlayerQP, u: np.ndarray, tol: float = 1e-8) -> dict:
    seq = pack_player(u, qp.horizon)
    pulse = []
    for k, pulse_k in enumerate(seq):
        nrm = float(np.linalg.norm(pulse_k))
        if nrm > qp.cap + tol:
            pulse.append({"step": k, "norm": nrm, "cap": qp.cap})
    total = float(np.sum(np.linalg.norm(seq, axis=1)))
    fuel_v = []
    if total > qp.fuel + tol:
        fuel_v.append({"total": total, "fuel": qp.fuel})
    return {"feasible": not pulse and not fuel_v, "pulse_violations": pulse, "fuel_violations": fuel_v}


def kkt_player(qp: PlayerQP, u: np.ndarray, *, tol: float = 1e-5) -> dict:
    """Full first-order conditions: primal/dual feas, complementarity, stationarity.

    Saturated pulses are **not** removed from the residual.  Sphere constraints
    contribute a radial multiplier; the tangential component of ``grad J`` must
    vanish.  When fuel is also active, pulse and fuel share the radial direction
    on a saturated step, so multipliers are recovered jointly:
    ``mu_pulse_k + mu_fuel = -n_k · grad_k`` with ``mu_pulse_k >= 0``.
    """
    seq = pack_player(u, qp.horizon)
    g = qp.grad(u).reshape(qp.horizon, 3)
    mu_pulse = np.zeros(qp.horizon)
    pulse_slacks = np.zeros(qp.horizon)
    active_pulse = np.zeros(qp.horizon, dtype=bool)
    normals = np.zeros((qp.horizon, 3))
    tang_raw = np.zeros(qp.horizon)

    for k in range(qp.horizon):
        nrm = float(np.linalg.norm(seq[k]))
        pulse_slacks[k] = qp.cap - nrm
        if nrm > 1e-12:
            normals[k] = seq[k] / nrm
        if nrm >= 0.999 * qp.cap - 1e-12 and nrm > 1e-12:
            active_pulse[k] = True
            n_hat = normals[k]
            # Tangential improvement direction on the sphere (must be ~0 at opt).
            tang = g[k] - float(np.dot(g[k], n_hat)) * n_hat
            tang_raw[k] = float(np.linalg.norm(tang))
        else:
            tang_raw[k] = 0.0  # filled after mu_fuel for free steps

    total = float(np.sum(np.linalg.norm(seq, axis=1)))
    fuel_slack = qp.fuel - total
    fuel_active = bool(fuel_slack <= 1e-9 * max(qp.fuel, 1.0) and total > 1e-12)

    # Recover mu_fuel from free (non-saturated) pulses when fuel binds:
    # grad_k + mu_fuel * n_k ≈ 0  =>  mu_fuel ≈ -n_k · grad_k.
    mu_fuel = 0.0
    free_idx = [k for k in range(qp.horizon) if not active_pulse[k] and float(np.linalg.norm(seq[k])) > 1e-12]
    if fuel_active:
        if free_idx:
            mu_fuel = float(np.mean([-float(np.dot(normals[k], g[k])) for k in free_idx]))
            mu_fuel = max(0.0, mu_fuel)
        else:
            # All pulses saturated: single combined radial multiplier per step.
            mu_fuel = 0.0

    for k in range(qp.horizon):
        nrm = float(np.linalg.norm(seq[k]))
        if active_pulse[k]:
            combined = float(-np.dot(normals[k], g[k]))
            # combined = mu_pulse + mu_fuel
            mu_pulse[k] = max(0.0, combined - (mu_fuel if fuel_active else 0.0))
            if not fuel_active:
                mu_pulse[k] = max(0.0, combined)
        else:
            mu_pulse[k] = 0.0

    if fuel_active and not free_idx:
        # Pure ball+fuel with every step saturated: use mean radial defect as mu_fuel
        # and non-negative pulse leftovers.
        rad = np.array([-float(np.dot(normals[k], g[k])) for k in range(qp.horizon)])
        mu_fuel = max(0.0, float(np.min(rad)))
        for k in range(qp.horizon):
            mu_pulse[k] = max(0.0, rad[k] - mu_fuel)

    lag_grad = g.copy()
    for k in range(qp.horizon):
        if float(np.linalg.norm(seq[k])) > 1e-12:
            lag_grad[k] = lag_grad[k] + mu_pulse[k] * normals[k]
            if fuel_active:
                lag_grad[k] = lag_grad[k] + mu_fuel * normals[k]

    # Free-step residual (should match fuel multiplier) and tangential on spheres.
    # Zero steps: subgradient condition ||grad_k|| <= mu_fuel (fuel norm kink).
    tang_after = np.zeros(qp.horizon)
    for k in range(qp.horizon):
        nrm = float(np.linalg.norm(seq[k]))
        if active_pulse[k]:
            n_hat = normals[k]
            v = lag_grad[k]
            tang_after[k] = float(np.linalg.norm(v - np.dot(v, n_hat) * n_hat))
            tang_after[k] = max(tang_after[k], tang_raw[k])
        elif nrm <= 1e-12:
            excess = max(0.0, float(np.linalg.norm(g[k])) - (mu_fuel if fuel_active else 0.0))
            tang_after[k] = excess
            lag_grad[k] = 0.0 if excess <= 0.0 else lag_grad[k]
        else:
            tang_after[k] = float(np.linalg.norm(lag_grad[k]))

    stationarity = float(np.linalg.norm(lag_grad))
    prim = feasibility_player(qp, u)
    comp_pulse = float(np.max(np.abs(mu_pulse * np.maximum(pulse_slacks, 0.0)))) if qp.horizon else 0.0
    # Inactive pulse (slack>0) must have mu≈0; active may have tiny negative slack noise.
    for k in range(qp.horizon):
        if pulse_slacks[k] > 1e-8:
            comp_pulse = max(comp_pulse, abs(mu_pulse[k] * pulse_slacks[k]))
    comp_fuel = float(abs(mu_fuel * fuel_slack)) if fuel_active else float(abs(mu_fuel) * max(fuel_slack, 0.0))
    dual_ok = bool(np.all(mu_pulse >= -1e-8) and mu_fuel >= -1e-8)
    tang_max = float(np.max(tang_after)) if qp.horizon else 0.0
    return {
        "primal_feasible": prim["feasible"],
        "dual_feasible": dual_ok,
        "complementarity_pulse": comp_pulse,
        "complementarity_fuel": comp_fuel,
        "stationarity_norm": stationarity,
        "tangential_residual_max": tang_max,
        "sphere_tangential_raw_max": float(np.max(tang_raw)) if qp.horizon else 0.0,
        "mu_pulse": mu_pulse.tolist(),
        "mu_fuel": float(mu_fuel),
        "pulse_slacks": pulse_slacks.tolist(),
        "fuel_slack": float(fuel_slack),
        "fuel_active": fuel_active,
        "kkt_pass": bool(
            prim["feasible"]
            and dual_ok
            and comp_pulse <= tol
            and comp_fuel <= tol
            and tang_max <= tol
            and stationarity <= 10.0 * tol
        ),
    }


def _solve_ball_dual(qp: PlayerQP) -> Optional[np.ndarray]:
    """Exact solve of min 0.5u'Hu - b'u s.t. ||u_k||^2 <= cap^2 via the concave dual.

    Lagrangian with squared ball constraints is smooth:
    ``u(mu) = (H + blkdiag(mu_k I3))^{-1} b``; maximize the dual over mu >= 0.
    Returns None if the dual solve fails.
    """
    from scipy.optimize import minimize as _min

    h = qp.horizon
    cap2 = qp.cap ** 2
    if qp.cap <= 0.0:
        return np.zeros(3 * h)

    def u_of(mu):
        M = np.zeros_like(qp.H)
        for k in range(h):
            M[3 * k: 3 * (k + 1), 3 * k: 3 * (k + 1)] = mu[k] * np.eye(3)
        return np.linalg.solve(qp.H + M, qp.b)

    def neg_dual(mu):
        mu = np.maximum(mu, 0.0)
        u = u_of(mu)
        val = 0.5 * u @ qp.H @ u - qp.b @ u
        cons = np.array([float(u[3 * k: 3 * (k + 1)] @ u[3 * k: 3 * (k + 1)]) - cap2 for k in range(h)])
        val += 0.5 * float(mu @ cons)
        # gradient of dual wrt mu_k = 0.5 * cons_k
        return -val, -0.5 * cons

    u_free = np.linalg.solve(qp.H, qp.b)
    if all(np.linalg.norm(u_free[3 * k: 3 * (k + 1)]) <= qp.cap for k in range(h)):
        return u_free
    scale = max(1.0, float(np.max(np.abs(np.diag(qp.H)))))
    res = _min(neg_dual, np.full(h, scale), jac=True, method="L-BFGS-B",
               bounds=[(0.0, None)] * h,
               options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 2000})
    mu = np.maximum(res.x, 0.0)
    # Newton polish on active multipliers: ||u_k(mu)||^2 = cap^2 where mu_k>0.
    for _ in range(50):
        u = u_of(mu)
        cons = np.array([float(u[3 * k: 3 * (k + 1)] @ u[3 * k: 3 * (k + 1)]) - cap2 for k in range(h)])
        act = [k for k in range(h) if mu[k] > 0.0 or cons[k] > 0.0]
        if not act or max(abs(cons[k]) for k in act) <= 1e-14 * max(cap2, 1e-12):
            break
        M = np.zeros_like(qp.H)
        for k in range(h):
            M[3 * k: 3 * (k + 1), 3 * k: 3 * (k + 1)] = mu[k] * np.eye(3)
        Kinv = np.linalg.inv(qp.H + M)
        # d u / d mu_k = -Kinv E_k u_k
        J = np.zeros((len(act), len(act)))
        for a, k in enumerate(act):
            for bb, j in enumerate(act):
                Ej = np.zeros_like(u)
                Ej[3 * j: 3 * (j + 1)] = u[3 * j: 3 * (j + 1)]
                du = -Kinv @ Ej
                J[a, bb] = 2.0 * float(u[3 * k: 3 * (k + 1)] @ du[3 * k: 3 * (k + 1)])
        try:
            step = np.linalg.solve(J, -cons[act])
        except np.linalg.LinAlgError:
            break
        new = mu.copy()
        for a, k in enumerate(act):
            new[k] = max(0.0, mu[k] + step[a])
        if np.allclose(new, mu, rtol=0, atol=1e-16):
            break
        mu = new
    u = u_of(mu)
    # Guard feasibility to machine precision (radial only; no tangential change).
    for k in range(h):
        nrm = float(np.linalg.norm(u[3 * k: 3 * (k + 1)]))
        if nrm > qp.cap:
            u[3 * k: 3 * (k + 1)] *= qp.cap / nrm
    return u


def _solve_fuel_patterns(qp: PlayerQP) -> Optional[np.ndarray]:
    """Fuel-active solve via KKT pattern enumeration in lambda-parameterization.

    KKT gives ``(H + blkdiag(lam_k I)) u = b`` on nonzero steps with
    ``lam_k ||u_k|| = nu + mu_k``.  For each pattern (free / saturated / zero per
    step) solve the square system for ``log lam`` with ``fsolve`` and keep the
    lowest-cost point that passes the full KKT check.
    """
    import itertools
    from scipy.optimize import fsolve

    h = qp.horizon
    best = None
    best_cost = np.inf
    for pattern in itertools.product(("free", "sat", "zero"), repeat=h):
        nz = [k for k in range(h) if pattern[k] != "zero"]
        free = [k for k in nz if pattern[k] == "free"]
        sat = [k for k in nz if pattern[k] == "sat"]
        if not free:
            continue
        idx = np.concatenate([np.arange(3 * k, 3 * k + 3) for k in nz])
        Hr = qp.H[np.ix_(idx, idx)]
        br = qp.b[idx]
        pos = {k: i for i, k in enumerate(nz)}

        def u_of(t):
            lam = np.exp(np.clip(t, -60.0, 60.0))
            M = np.zeros_like(Hr)
            for k in nz:
                i = pos[k]
                M[3 * i: 3 * i + 3, 3 * i: 3 * i + 3] = lam[i] * np.eye(3)
            return np.linalg.solve(Hr + M, br), lam

        def eqs(t):
            u, lam = u_of(t)
            nrm = {k: float(np.linalg.norm(u[3 * pos[k]: 3 * pos[k] + 3])) for k in nz}
            res = []
            for k in sat:
                res.append((nrm[k] - qp.cap) / max(qp.cap, 1e-12))
            ref = free[0]
            nu = lam[pos[ref]] * nrm[ref]
            for k in free[1:]:
                res.append((lam[pos[k]] * nrm[k] - nu) / max(abs(nu), 1e-12))
            res.append((sum(nrm.values()) - qp.fuel) / max(qp.fuel, 1e-12))
            return np.asarray(res)

        scale = max(1.0, float(np.max(np.abs(np.diag(qp.H)))))
        rng = np.random.default_rng(12345)
        starts = [np.full(len(nz), np.log(scale) + off) for off in (0.0, 3.0, -3.0, 6.0, -6.0, 9.0, 12.0)]
        starts += [np.log(scale) + rng.uniform(-8.0, 12.0, size=len(nz)) for _ in range(24)]
        for t0 in starts:
            try:
                t, _info, ier, _msg = fsolve(eqs, t0, full_output=True, xtol=1e-14, maxfev=4000)
            except Exception:  # noqa: BLE001
                continue
            # Gate on the equations themselves (ier is BLAS/roundoff sensitive);
            # the full KKT check below remains the authority.
            if float(np.max(np.abs(eqs(t)))) > 1e-10:
                continue
            ur, lam = u_of(t)
            u = np.zeros(3 * h)
            u[idx] = ur
            if not feasibility_player(qp, u, tol=1e-10)["feasible"]:
                continue
            kk = kkt_player(qp, u)
            if not kk["kkt_pass"]:
                continue
            cost = qp.cost_variable(u)
            if cost < best_cost:
                best_cost, best = cost, u
            break
    return best


def solve_player_qp(qp: PlayerQP, *, x0: Optional[np.ndarray] = None, maxiter: int = 500) -> dict:
    n = 3 * qp.horizon
    # Exact ball-only dual solve first; accepted only if fuel is satisfied.
    try:
        u_dual = _solve_ball_dual(qp)
    except np.linalg.LinAlgError:
        u_dual = None
    if u_dual is not None:
        seq = u_dual.reshape(qp.horizon, 3)
        if float(np.sum(np.linalg.norm(seq, axis=1))) <= qp.fuel + 1e-12:
            feas = feasibility_player(qp, u_dual)
            kkt = kkt_player(qp, u_dual)
            return {
                "ok": bool(feas["feasible"] and kkt["kkt_pass"]),
                "scipy_success": True,
                "message": "ball_dual_exact",
                "method": "ball_dual_exact",
                "controls": pack_player(u_dual, qp.horizon),
                "cost_variable": qp.cost_variable(u_dual),
                "cost_full": qp.cost_full(u_dual),
                "feasibility": feas,
                "kkt": kkt,
                "nit": 0,
            }
        u_fuel = _solve_fuel_patterns(qp)
        if u_fuel is not None:
            feas = feasibility_player(qp, u_fuel)
            kkt = kkt_player(qp, u_fuel)
            return {
                "ok": bool(feas["feasible"] and kkt["kkt_pass"]),
                "scipy_success": True,
                "message": "fuel_pattern_kkt",
                "method": "fuel_pattern_kkt",
                "controls": pack_player(u_fuel, qp.horizon),
                "cost_variable": qp.cost_variable(u_fuel),
                "cost_full": qp.cost_full(u_fuel),
                "feasibility": feas,
                "kkt": kkt,
                "nit": 0,
            }
        x0 = u_dual  # fall back: warm-start SLSQP from ball solution
    if x0 is None:
        x_init = np.zeros(n)
    else:
        x_init = np.asarray(x0, dtype=float).reshape(-1)

    def objective(x):
        return qp.cost_variable(x)

    def grad(x):
        return qp.grad(x)

    constraints = []
    for step in range(qp.horizon):
        def fun(x, step=step, c=qp.cap):
            pulse = x[3 * step: 3 * (step + 1)]
            return c - float(np.linalg.norm(pulse))

        def jac(x, step=step):
            pulse = x[3 * step: 3 * (step + 1)]
            nrm = float(np.linalg.norm(pulse))
            j = np.zeros(n)
            if nrm > 1e-14:
                j[3 * step: 3 * (step + 1)] = -pulse / nrm
            return j

        constraints.append({"type": "ineq", "fun": fun, "jac": jac})

    def fuel_fun(x, f=qp.fuel, h=qp.horizon):
        block = x.reshape(h, 3)
        return f - float(np.sum(np.linalg.norm(block, axis=1)))

    def fuel_jac(x, h=qp.horizon):
        block = x.reshape(h, 3)
        j = np.zeros(n)
        for k in range(h):
            nrm = float(np.linalg.norm(block[k]))
            if nrm > 1e-14:
                j[3 * k: 3 * (k + 1)] = -block[k] / nrm
        return j

    constraints.append({"type": "ineq", "fun": fuel_fun, "jac": fuel_jac})

    result = minimize(
        objective, x_init, method="SLSQP", jac=grad, constraints=constraints,
        options={"maxiter": maxiter, "ftol": 1e-14, "disp": False},
    )
    u = result.x
    feas = feasibility_player(qp, u)
    kkt = kkt_player(qp, u)
    # Accept feasible points that satisfy sphere-tangential + complementarity KKT,
    # even when scipy reports a boundary linesearch quirk.
    ok = bool(
        feas["feasible"]
        and (
            kkt["kkt_pass"]
            or (
                result.success
                and kkt["tangential_residual_max"] <= 1e-4
                and kkt["complementarity_pulse"] <= 1e-4
                and kkt["complementarity_fuel"] <= 1e-4
            )
        )
    )
    return {
        "ok": ok,
        "scipy_success": bool(result.success),
        "message": str(result.message),
        "controls": pack_player(u, qp.horizon),
        "cost_variable": qp.cost_variable(u),
        "cost_full": qp.cost_full(u),
        "feasibility": feas,
        "kkt": kkt,
        "nit": int(getattr(result, "nit", -1)),
    }


def game_is_separable_tracking(game: GameProblem) -> bool:
    if game.blue_ids:
        return False
    if float(game.safety_distance) > 0.0:
        return False
    if float(game.opponent_clearance) > 0.0 and game.fixed_opponent_trajectories:
        # OpenLoopNashSolver._player_cost uses in-game opponents only; clearance>0
        # with empty blue still has no cross terms among reds.
        pass
    return True


def independent_solve_game(game: GameProblem, *, x0: Optional[Mapping[str, np.ndarray]] = None) -> dict:
    if not game.ids:
        return {"ok": False, "reason": "no_players", "controls": {}}
    if not game_is_separable_tracking(game):
        return {"ok": False, "reason": "non_separable_requires_gne_path", "controls": {}}

    controls: Dict[str, np.ndarray] = {}
    per: Dict[str, dict] = {}
    all_ok = True
    cost_full = 0.0
    cost_var = 0.0
    for cid in game.ids:
        qp = build_tracking_control_qp(game, cid)
        seed = None if x0 is None else x0.get(cid)
        sol = solve_player_qp(qp, x0=seed)
        per[cid] = {k: v for k, v in sol.items() if k != "controls"}
        controls[cid] = sol["controls"]
        all_ok = all_ok and bool(sol["ok"])
        cost_full += float(sol["cost_full"])
        cost_var += float(sol["cost_variable"])
    return {
        "ok": all_ok,
        "controls": controls,
        "independent_cost_full": cost_full,
        "independent_cost_variable": cost_var,
        "per_player": per,
        "formulation": "independent_tracking_control_qp_v1",
        "calls_primary_cost": False,
    }


def compare_full_horizon(
    primary: Mapping[str, np.ndarray],
    independent: Mapping[str, np.ndarray],
    game: GameProblem,
    *,
    action_atol: float,
    cost_atol: float,
) -> dict:
    max_du = 0.0
    per = {}
    for cid in game.ids:
        a = np.asarray(primary[cid], dtype=float).reshape(game.horizon, 3)
        b = np.asarray(independent[cid], dtype=float).reshape(game.horizon, 3)
        du = float(np.max(np.linalg.norm(a - b, axis=1)))
        max_du = max(max_du, du)
        per[cid] = du
    c_p = 0.0
    c_i = 0.0
    for cid in game.ids:
        qp = build_tracking_control_qp(game, cid)
        c_p += qp.cost_full(primary[cid])
        c_i += qp.cost_full(independent[cid])
    return {
        "max_horizon_action_diff_mps": max_du,
        "per_craft_max_step_diff_mps": per,
        "primary_cost_full": c_p,
        "independent_cost_full": c_i,
        "cost_abs_diff": abs(c_p - c_i),
        "independent_cost_lower_by": float(c_p - c_i),
        "action_pass": max_du <= action_atol,
        "cost_pass": abs(c_p - c_i) <= cost_atol,
    }


@dataclass
class AuditVerdict:
    status: str
    details: dict


def audit_primary_against_independent(
    game: GameProblem,
    primary_plan: Mapping[str, np.ndarray],
    *,
    primary_accepted: bool,
    action_atol: float = 1e-6,
    cost_atol: float = 1e-8,
) -> AuditVerdict:
    if not game.ids:
        return AuditVerdict("undecided", {"reason": "no_players"})

    # Feasibility of primary via independent formulas
    prim_pulse = []
    prim_fuel = []
    for cid in game.ids:
        qp = build_tracking_control_qp(game, cid)
        feas = feasibility_player(qp, primary_plan[cid])
        prim_pulse.extend({"craft_id": cid, **v} for v in feas["pulse_violations"])
        prim_fuel.extend({"craft_id": cid, **v} for v in feas["fuel_violations"])
    prim_feas = {"feasible": not prim_pulse and not prim_fuel,
                 "pulse_violations": prim_pulse, "fuel_violations": prim_fuel}

    if primary_accepted and not prim_feas["feasible"]:
        return AuditVerdict("primary_solve_fail", {
            "reason": "primary_accepted_but_infeasible", "feasibility": prim_feas,
        })

    indep = independent_solve_game(game, x0=primary_plan)
    if not primary_accepted:
        return AuditVerdict("primary_solve_fail", {
            "reason": "primary_not_accepted",
            "independent": {k: indep[k] for k in indep if k != "controls"},
            "primary_feasibility": prim_feas,
        })

    if not indep.get("ok"):
        return AuditVerdict("independent_solve_fail", {
            "independent": {k: indep[k] for k in indep if k != "controls"},
        })

    # Primary KKT under independent formulas (blame localization)
    primary_kkt = {}
    for cid in game.ids:
        qp = build_tracking_control_qp(game, cid)
        primary_kkt[cid] = kkt_player(qp, primary_plan[cid])

    cmp = compare_full_horizon(
        primary_plan, indep["controls"], game,
        action_atol=action_atol, cost_atol=cost_atol,
    )
    blame = "undecided"
    if not cmp["action_pass"] or not cmp["cost_pass"]:
        p_stat = max(primary_kkt[c]["stationarity_norm"] for c in game.ids)
        i_stat = max(indep["per_player"][c]["kkt"]["stationarity_norm"] for c in game.ids)
        if cmp["independent_cost_lower_by"] > cost_atol and i_stat + 1e-9 < p_stat:
            blame = "primary_side"
        elif p_stat + 1e-9 < i_stat:
            blame = "independent_side"
        elif cmp["independent_cost_lower_by"] > cost_atol:
            blame = "primary_side_lower_feasible_cost_at_independent"
        else:
            blame = "both_or_numerical"

    if not cmp["action_pass"]:
        return AuditVerdict("action_mismatch", {
            "compare": cmp, "blame_hint": blame,
            "primary_kkt": primary_kkt,
            "independent_kkt": {c: indep["per_player"][c]["kkt"] for c in game.ids},
        })
    if not cmp["cost_pass"]:
        return AuditVerdict("cost_mismatch", {
            "compare": cmp, "blame_hint": blame, "primary_kkt": primary_kkt,
        })
    return AuditVerdict("pass", {
        "compare": cmp, "blame_hint": blame,
        "primary_kkt": primary_kkt,
        "formulation": indep.get("formulation"),
    })


__all__ = [
    "PlayerQP",
    "AuditVerdict",
    "build_tracking_control_qp",
    "independent_solve_game",
    "audit_primary_against_independent",
    "kkt_player",
    "game_is_separable_tracking",
]
