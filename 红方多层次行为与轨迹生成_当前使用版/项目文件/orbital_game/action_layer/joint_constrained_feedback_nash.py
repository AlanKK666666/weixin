"""Joint red+blue action-constrained feedback Nash for the two-cycle game.

Solution concept (stagewise subgame perfect):

* stage-1 policy ``gamma_1(x1, f1)``: Nash equilibrium of the remaining one-step
  game at joint state ``x1`` with private pulse balls
  ``||v_i|| <= min(max_impulse_i, f1_i)`` where ``f1_i = fuel_i - ||u0_i||``;
* stage-0 action ``u0*``: Nash equilibrium of the game whose payoff for player
  ``i`` is ``V_i(u) = J_i(u, gamma_1(x1(u), f1(u)))``.

This is neither the minimiser of the summed cost nor an open-loop equilibrium:
each player's stage-0 deviation is evaluated with every player's stage-1
reaction.  Costs must be quadratic in states/controls (three_scene_v1 pair
model, safety_distance <= 0, CW rollout without perturbation); pair targets
are frozen at the solve-time state so the stage-1 subgame is the same game.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
from scipy.optimize import brentq, minimize

from .game_problem import GameProblem, PlayerSpec
from .open_loop_nash import OpenLoopNashSolver

VERSION = "joint_cfn_v1_20261013"
SOLUTION_CLASS = "constrained_feedback_nash_joint"
H_U, H_POS, H_VEL = 10.0, 1000.0, 1.0
NE_ACTION_TOL = 1e-10
DEVIATION_GAIN_TOL = 1e-8


def supports_joint_quadratic(game: GameProblem) -> Tuple[bool, str]:
    if game.horizon != 2:
        return False, "horizon_not_2"
    if game.role_cost_model != "three_scene_v1":
        return False, "role_cost_model_not_three_scene_v1"
    if float(game.safety_distance) > 0.0:
        return False, "safety_distance_positive"
    if str(game.optimization_dynamics or game.dynamics_backend) != "cw":
        return False, "non_cw_dynamics"
    if game.perturbation is not None and str(getattr(game.perturbation, "model", "none")) != "none":
        return False, "perturbation_active"
    return True, "ok"


# --------------------------------------------------------------- game copies
def _copy_game(game: GameProblem, states: Mapping[str, np.ndarray], refs: Mapping[str, np.ndarray],
               horizon: int, frozen) -> GameProblem:
    players = []
    for p in game.players:
        A, B = game.model(p.id)
        players.append(PlayerSpec(
            id=p.id, team=p.team, state=np.asarray(states[p.id], dtype=float).reshape(6),
            fuel=float(p.fuel), max_impulse=float(p.max_impulse), role=p.role,
            track_w=float(p.track_w), escape_w=float(p.escape_w), A=A, B=B,
            reference=np.asarray(refs[p.id], dtype=float), intent=p.intent,
            interaction_target_id=p.interaction_target_id,
        ))
    return GameProblem(
        players=players, horizon=horizon, dt=game.dt, n_mean=game.n_mean,
        dynamics_backend=game.dynamics_backend, optimization_dynamics=game.optimization_dynamics,
        perturbation=None, safety_distance=game.safety_distance, capture_radius=game.capture_radius,
        ring_radius_m=game.ring_radius_m, opponent_clearance=game.opponent_clearance,
        max_range=game.max_range, control_effort_w=game.control_effort_w,
        velocity_track_w=game.velocity_track_w, comm_graph=dict(game.comm_graph),
        scenario_mode=game.scenario_mode, role_cost_model=game.role_cost_model,
        frozen_interaction_targets=frozen,
    )


def _all_player_costs(game: GameProblem, seqs: Mapping[str, np.ndarray]) -> np.ndarray:
    costs, _ = OpenLoopNashSolver(game)._all_costs(seqs)
    return np.array([costs[c] for c in game.ids], dtype=float)


def _polarize(f: Callable[[np.ndarray], np.ndarray], h: np.ndarray, pairs_mask: np.ndarray):
    """Exact quadratic of a vector of quadratic functions by superposition."""
    dim = len(h)
    c = f(np.zeros(dim))
    n = len(c)
    plus = np.zeros((dim, n))
    minus = np.zeros((dim, n))
    for a in range(dim):
        e = np.zeros(dim); e[a] = h[a]
        plus[a] = f(e); minus[a] = f(-e)
    g = ((plus - minus) / (2.0 * h[:, None])).T
    Q = np.zeros((n, dim, dim))
    for a in range(dim):
        Q[:, a, a] = (plus[a] + minus[a] - 2.0 * c) / h[a] ** 2
    for a in range(dim):
        for b in range(a + 1, dim):
            if not pairs_mask[a, b]:
                continue
            e = np.zeros(dim); e[a] = h[a]; e[b] = h[b]
            val = (f(e) - plus[a] - plus[b] + c) / (h[a] * h[b])
            Q[:, a, b] = val
            Q[:, b, a] = val
    return Q, g, c


# ------------------------------------------------------------- stage model
@dataclass
class JointStageModel:
    ids: List[str]
    x0: np.ndarray                 # (6n,)
    x1_free: np.ndarray            # (6n,) stage-1 state with zero stage-0 control
    Gamma0: np.ndarray             # (6n, 3n) x1 = x1_free + Gamma0 u
    Qf: np.ndarray                 # (n, 6n, 6n) full-horizon cost Hessian over U=(u, v)
    gf: np.ndarray                 # (n, 6n)
    cf: np.ndarray                 # (n,)
    M: np.ndarray                  # (3n, 3n) stage-1 pseudo-gradient Jacobian
    N: np.ndarray                  # (3n, 6n) stage-1 pseudo-gradient state dependence
    q0: np.ndarray                 # (3n,)
    max_impulse: np.ndarray        # (n,)
    fuel: np.ndarray               # (n,)
    consistency: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.ids)

    def u_index(self, i: int) -> slice:
        return slice(3 * i, 3 * i + 3)

    def v_index(self, i: int) -> slice:
        return slice(3 * self.n + 3 * i, 3 * self.n + 3 * i + 3)

    def full_costs(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        U = np.concatenate([u, v])
        return np.array([0.5 * U @ self.Qf[i] @ U + self.gf[i] @ U + self.cf[i] for i in range(self.n)])

    def full_grad(self, i: int, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        U = np.concatenate([u, v])
        return self.Qf[i] @ U + self.gf[i]

    def caps1(self, u: np.ndarray, f1_override: Optional[np.ndarray] = None) -> np.ndarray:
        if f1_override is not None:
            f1 = np.asarray(f1_override, dtype=float)
        else:
            f1 = self.fuel - np.linalg.norm(u.reshape(self.n, 3), axis=1)
        return np.clip(np.minimum(self.max_impulse, f1), 0.0, None)

    def caps0(self) -> np.ndarray:
        return np.clip(np.minimum(self.max_impulse, self.fuel), 0.0, None)


def extract_stage_model(game: GameProblem) -> JointStageModel:
    ok, why = supports_joint_quadratic(game)
    if not ok:
        raise ValueError(f"joint constrained feedback Nash unsupported: {why}")
    ids = list(game.ids)
    n = len(ids)
    frozen = dict(game.frozen_interaction_targets) or game.freeze_interactions()
    base = _copy_game(game, {p.id: p.state for p in game.players},
                      {c: game.references[c] for c in ids}, 2, frozen)
    zero2 = {c: np.zeros((2, 3)) for c in ids}
    x0 = np.concatenate([np.asarray(base.player(c).state, dtype=float) for c in ids])
    free = base.rollout_all(zero2)
    x1_free = np.concatenate([free[c][1] for c in ids])
    Gamma0 = np.zeros((6 * n, 3 * n))
    for i, c in enumerate(ids):
        for a in range(3):
            seq = np.zeros((2, 3)); seq[0, a] = 1.0
            Gamma0[6 * i:6 * i + 6, 3 * i + a] = base.rollout_one(c, seq)[1] - free[c][1]

    def full_f(U):
        seqs = {c: np.stack([U[3 * i:3 * i + 3], U[3 * n + 3 * i:3 * n + 3 * i + 3]]) for i, c in enumerate(ids)}
        return _all_player_costs(base, seqs)

    Qf, gf, cf = _polarize(full_f, np.full(6 * n, H_U), np.ones((6 * n, 6 * n), dtype=bool))

    refs1 = {}
    for c in ids:
        ref = np.asarray(game.references[c], dtype=float)
        r = ref[1:3]
        if len(r) < 2:
            r = np.vstack([r, np.repeat(r[-1:], 2 - len(r), axis=0)])
        refs1[c] = r
    x1_states = {c: x1_free[6 * i:6 * i + 6] for i, c in enumerate(ids)}

    def tail_f(z):
        dx = z[:6 * n]
        v = z[6 * n:]
        st = {c: x1_states[c] + dx[6 * i:6 * i + 6] for i, c in enumerate(ids)}
        sub = _copy_game(game, st, refs1, 1, frozen)
        return _all_player_costs(sub, {c: v[3 * i:3 * i + 3].reshape(1, 3) for i, c in enumerate(ids)})

    h_tail = np.concatenate([np.tile([H_POS] * 3 + [H_VEL] * 3, n), np.full(3 * n, H_U)])
    dim = 9 * n
    mask = np.zeros((dim, dim), dtype=bool)
    mask[6 * n:, :] = True
    mask[:, 6 * n:] = True
    Qt, gt, _ = _polarize(tail_f, h_tail, mask)
    M = np.zeros((3 * n, 3 * n)); Nm = np.zeros((3 * n, 6 * n)); q0 = np.zeros(3 * n)
    for i in range(n):
        rows = slice(6 * n + 3 * i, 6 * n + 3 * i + 3)
        M[3 * i:3 * i + 3] = Qt[i][rows, 6 * n:]
        Nm[3 * i:3 * i + 3] = Qt[i][rows, :6 * n]
        q0[3 * i:3 * i + 3] = gt[i][rows]
    # Separability: J_full(u, v) - J_tail(Gamma0 u, v) must not depend on v.
    worst = 0.0
    scale = 0.0
    for i in range(n):
        vv_full = Qf[i][3 * n:, 3 * n:]
        vv_tail = Qt[i][6 * n:, 6 * n:]
        vu_full = Qf[i][3 * n:, :3 * n]
        vu_tail = Qt[i][6 * n:, :6 * n] @ Gamma0
        g_full = gf[i][3 * n:]
        g_tail = gt[i][6 * n:]
        worst = max(worst, float(np.max(np.abs(vv_full - vv_tail))), float(np.max(np.abs(vu_full - vu_tail))),
                    float(np.max(np.abs(g_full - g_tail))))
        scale = max(scale, float(np.max(np.abs(vv_full))), float(np.max(np.abs(g_full))))
    caps = np.array([float(base.player(c).max_impulse) for c in ids])
    fuel = np.array([float(base.player(c).fuel) for c in ids])
    return JointStageModel(
        ids=ids, x0=x0, x1_free=x1_free, Gamma0=Gamma0, Qf=Qf, gf=gf, cf=cf,
        M=M, N=Nm, q0=q0, max_impulse=caps, fuel=fuel,
        consistency={"stage_separability_abs": worst, "scale": scale,
                     "stage_separability_rel": worst / max(scale, 1e-300),
                     "frozen_interactions": {k: [v[0], np.asarray(v[1]).tolist()] for k, v in frozen.items()}},
    )


# ----------------------------------------------------------- stage-1 game
def trust_region_ball(P: np.ndarray, r: np.ndarray, c: float) -> np.ndarray:
    """argmin 0.5 y'Py + r'y s.t. ||y|| <= c (P symmetric positive definite)."""
    if c <= 0.0:
        return np.zeros_like(r)
    P = 0.5 * (P + P.T)
    w, V = np.linalg.eigh(P)
    rt = V.T @ r
    y = -V @ (rt / w)
    if np.linalg.norm(y) <= c:
        return y

    def phi(lam):
        return float(np.linalg.norm(rt / (w + lam))) - c

    lo = 0.0
    hi = max(1.0, float(np.linalg.norm(r)) / c)
    while phi(hi) > 0.0:
        hi *= 2.0
    lam = brentq(phi, lo, hi, xtol=1e-300, rtol=4 * np.finfo(float).eps, maxiter=500)
    y = -V @ (rt / (w + lam))
    return y * (c / np.linalg.norm(y))


def _block_norms(v: np.ndarray) -> np.ndarray:
    return np.linalg.norm(v.reshape(-1, 3), axis=1)


def stage1_best_response_residual(M, q, caps, v) -> np.ndarray:
    n = len(caps)
    F = M @ v + q
    out = np.zeros(n)
    for i in range(n):
        s = slice(3 * i, 3 * i + 3)
        P = M[s, s]
        r = F[s] - P @ v[s]
        out[i] = float(np.linalg.norm(trust_region_ball(P, r, caps[i]) - v[s]))
    return out


def _active_newton(M, q, caps, S, v_init, iters=60):
    n = len(caps)
    Sl = sorted(S)
    v = v_init.copy()
    for i in Sl:
        s = slice(3 * i, 3 * i + 3)
        nv = np.linalg.norm(v[s])
        if nv < 1e-14:
            d = -(M @ v + q)[s]
            v[s] = caps[i] * (d / np.linalg.norm(d) if np.linalg.norm(d) > 0 else np.array([1.0, 0, 0]))
        else:
            v[s] *= caps[i] / nv
    F = M @ v + q
    mu = np.array([max(0.0, -float(v[3 * i:3 * i + 3] @ F[3 * i:3 * i + 3]) / (2.0 * caps[i] ** 2)) for i in Sl])
    m = len(Sl)
    for _ in range(iters):
        R = M @ v + q
        for k, i in enumerate(Sl):
            R[3 * i:3 * i + 3] += 2.0 * mu[k] * v[3 * i:3 * i + 3]
        E = np.array([0.5 * (v[3 * i:3 * i + 3] @ v[3 * i:3 * i + 3] - caps[i] ** 2) for i in Sl])
        res = np.concatenate([R, E])
        if float(np.max(np.abs(res))) <= 1e-15 * (1.0 + float(np.max(np.abs(q)))):
            break
        J = np.zeros((3 * n + m, 3 * n + m))
        J[:3 * n, :3 * n] = M
        for k, i in enumerate(Sl):
            s = slice(3 * i, 3 * i + 3)
            J[s, s] += 2.0 * mu[k] * np.eye(3)
            J[s, 3 * n + k] = 2.0 * v[s]
            J[3 * n + k, s] = v[s]
        try:
            d = np.linalg.solve(J, -res)
        except np.linalg.LinAlgError:
            return v, mu, False
        v = v + d[:3 * n]
        mu = mu + d[3 * n:]
    return v, mu, True


def stage1_nash(M, q, caps, v0: Optional[np.ndarray] = None, certify: bool = False) -> dict:
    """Nash equilibrium of the one-step game F(v)=Mv+q over private balls."""
    n = len(caps)
    fixed = [i for i in range(n) if caps[i] <= 1e-12]
    free = [i for i in range(n) if i not in fixed]
    idx = np.concatenate([np.arange(3 * i, 3 * i + 3) for i in free]) if free else np.zeros(0, int)
    out_v = np.zeros(3 * n)
    if not free:
        return {"ok": True, "v": out_v, "mu": np.zeros(n), "active": [], "method": "all_fixed_zero",
                "kkt_residual": 0.0, "br_residual": np.zeros(n)}
    Mf = M[np.ix_(idx, idx)]
    qf = q[idx]
    cf = caps[free]
    nf = len(free)
    try:
        v = np.linalg.solve(Mf, -qf) if v0 is None else np.asarray(v0, dtype=float)[idx].copy()
    except np.linalg.LinAlgError:
        v = np.zeros(3 * nf)
    S = {k for k in range(nf) if np.linalg.norm(v[3 * k:3 * k + 3]) > cf[k] * (1 + 1e-12)}
    if v0 is not None:
        S |= {k for k in range(nf) if np.linalg.norm(v[3 * k:3 * k + 3]) >= cf[k] * (1 - 1e-9)}
    method = "active_set_newton"
    seen = set()
    ok = False
    mu_f = np.zeros(nf)
    for _ in range(4 * nf + 10):
        key = tuple(sorted(S))
        if key in seen:
            break
        seen.add(key)
        v_try, mu_try, conv = _active_newton(Mf, qf, cf, S, v)
        if not conv:
            break
        Sl = sorted(S)
        mu_full = np.zeros(nf)
        for k, i in enumerate(Sl):
            mu_full[i] = mu_try[k]
        add = {k for k in range(nf) if k not in S and np.linalg.norm(v_try[3 * k:3 * k + 3]) > cf[k] * (1 + 1e-12)}
        drop = {k for k in S if mu_full[k] < -1e-14}
        v = v_try
        mu_f = mu_full
        if not add and not drop:
            ok = True
            break
        S = (S | add) - drop
    if not ok:
        method = "gauss_seidel_fallback"
        for _ in range(20000):
            delta = 0.0
            for k in range(nf):
                s = slice(3 * k, 3 * k + 3)
                F = Mf @ v + qf
                P = Mf[s, s]
                y = trust_region_ball(P, F[s] - P @ v[s], cf[k])
                delta = max(delta, float(np.linalg.norm(y - v[s])))
                v[s] = y
            if delta <= 1e-15:
                break
        S = {k for k in range(nf) if np.linalg.norm(v[3 * k:3 * k + 3]) >= cf[k] * (1 - 1e-12)}
        v, mu_try, conv = _active_newton(Mf, qf, cf, S, v)
        mu_f = np.zeros(nf)
        for k, i in enumerate(sorted(S)):
            mu_f[i] = mu_try[k]
    out_v[idx] = v
    mu = np.zeros(n)
    for k, i in enumerate(free):
        mu[i] = mu_f[k]
    active = [free[k] for k in sorted(S)]
    # Each player's problem is strictly convex, so KKT of every player <=> Nash.
    F = M @ out_v + q
    kkt = 0.0
    scale = 1.0 + float(np.max(np.abs(q)))
    for i in free:
        s = slice(3 * i, 3 * i + 3)
        if i in active:
            kkt = max(kkt, float(np.max(np.abs(F[s] + 2.0 * mu[i] * out_v[s]))),
                      abs(float(np.linalg.norm(out_v[s])) - caps[i]))
        else:
            kkt = max(kkt, float(np.max(np.abs(F[s]))),
                      max(0.0, float(np.linalg.norm(out_v[s])) - caps[i]))
    ok = bool(kkt <= 1e-12 * scale and (np.all(mu[active] >= -1e-12) if active else True))
    out = {"ok": ok, "v": out_v, "mu": mu, "active": active, "method": method, "kkt_residual": kkt}
    if certify:
        out["br_residual"] = stage1_best_response_residual(M, q, caps, out_v)
        out["ok"] = bool(ok and np.all(out["br_residual"] <= NE_ACTION_TOL))
    return out


def stage1_sensitivity(M, N, caps, sol: dict) -> Tuple[np.ndarray, np.ndarray]:
    """dv/dx1 (3n x 6n) and dv/dcap (3n x n) on the solution's active set."""
    n = len(caps)
    v = sol["v"]
    mu = sol["mu"]
    free = [i for i in range(n) if caps[i] > 1e-12]
    act = [i for i in sol["active"]]
    idx = np.concatenate([np.arange(3 * i, 3 * i + 3) for i in free]) if free else np.zeros(0, int)
    nf = len(idx)
    m = len(act)
    J = np.zeros((nf + m, nf + m))
    J[:nf, :nf] = M[np.ix_(idx, idx)]
    pos = {i: k for k, i in enumerate(free)}
    for k, i in enumerate(act):
        s = slice(3 * pos[i], 3 * pos[i] + 3)
        J[s, s] += 2.0 * mu[i] * np.eye(3)
        J[s, nf + k] = 2.0 * v[3 * i:3 * i + 3]
        J[nf + k, s] = v[3 * i:3 * i + 3]
    rhs_x = np.zeros((nf + m, N.shape[1]))
    rhs_x[:nf] = N[idx]
    rhs_c = np.zeros((nf + m, n))
    for k, i in enumerate(act):
        rhs_c[nf + k, i] = -caps[i]
    dx = -np.linalg.solve(J, rhs_x)
    dc = -np.linalg.solve(J, rhs_c)
    dv_dx = np.zeros((3 * n, N.shape[1]))
    dv_dc = np.zeros((3 * n, n))
    dv_dx[idx] = dx[:nf]
    dv_dc[idx] = dc[:nf]
    return dv_dx, dv_dc


# ----------------------------------------------------------- stage-0 game
class Stage0Game:
    def __init__(self, model: JointStageModel):
        self.m = model
        self.n = model.n
        self._warm: Optional[np.ndarray] = None

    def gamma1(self, u: np.ndarray, dx_extra: Optional[np.ndarray] = None,
               f1_override: Optional[np.ndarray] = None) -> Tuple[dict, np.ndarray, np.ndarray]:
        m = self.m
        dx1 = m.Gamma0 @ u
        if dx_extra is not None:
            dx1 = dx1 + dx_extra
        caps = m.caps1(u, f1_override)
        sol = stage1_nash(m.M, m.N @ dx1 + m.q0, caps, v0=self._warm)
        if not sol["ok"]:
            sol = stage1_nash(m.M, m.N @ dx1 + m.q0, caps)
        if sol["ok"]:
            self._warm = sol["v"]
        return sol, dx1, caps

    def value(self, i: int, u: np.ndarray) -> float:
        sol, _, _ = self.gamma1(u)
        return float(self.m.full_costs(u, sol["v"])[i])

    def value_grad(self, i: int, u: np.ndarray) -> Tuple[float, np.ndarray]:
        m = self.m
        sol, dx1, caps = self.gamma1(u)
        v = sol["v"]
        val = float(m.full_costs(u, v)[i])
        dv_dx, dv_dc = stage1_sensitivity(m.M, m.N, caps, sol)
        G = m.full_grad(i, u, v)
        s = m.u_index(i)
        dv_dui = dv_dx @ m.Gamma0[:, s]
        ui = u[s]
        nu = float(np.linalg.norm(ui))
        f1 = m.fuel[i] - nu
        if f1 < m.max_impulse[i] and f1 > 1e-12 and nu > 1e-15:
            dv_dui = dv_dui + np.outer(dv_dc[:, i], -ui / nu)
        grad = G[s] + dv_dui.T @ G[3 * self.n:]
        return val, grad


def _sphere_points(k: int) -> np.ndarray:
    idx = np.arange(k) + 0.5
    phi = np.arccos(1 - 2 * idx / k)
    theta = np.pi * (1 + 5 ** 0.5) * idx
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


def _local_min_ball(fun_grad, y0, c, prox=None, newton_first: bool = False):
    """Local minimiser of a smooth function over ||y|| <= c (SLSQP + KKT Newton polish;
    ``newton_first`` tries the KKT Newton from ``y0`` and falls back to SLSQP)."""
    if c <= 1e-12:
        return np.zeros(3), fun_grad(np.zeros(3))[0]

    cache: Dict[bytes, Tuple[float, np.ndarray]] = {}

    def fg(y):
        key = np.asarray(y, dtype=float).tobytes()
        hit = cache.get(key)
        if hit is not None:
            return hit
        val, g = fun_grad(np.asarray(y, dtype=float))
        if prox is not None:
            rho, a = prox
            val += 0.5 * rho * float((y - a) @ (y - a))
            g = g + rho * (y - a)
        if len(cache) > 64:
            cache.clear()
        cache[key] = (val, g)
        return val, g

    if newton_first:
        y = np.asarray(y0, dtype=float).copy()
        if np.linalg.norm(y) > c:
            y *= c / np.linalg.norm(y)
        y, best_val = _kkt_polish(fg, y, c, fg(y)[0], iters=20)
        g = fg(y)[1]
        nrm = float(np.linalg.norm(y))
        if nrm >= c * (1 - 1e-9):
            t = y / nrm
            kkt = float(np.linalg.norm(g - (t @ g) * t)) if float(t @ g) <= 0 else np.inf
        else:
            kkt = float(np.linalg.norm(g))
        if kkt <= 1e-9 * (1.0 + float(np.linalg.norm(fg(np.zeros(3))[1]))):
            return y, best_val
    res = minimize(lambda y: fg(y)[0], y0, jac=lambda y: fg(y)[1], method="SLSQP",
                   constraints=[{"type": "ineq", "fun": lambda y: c * c - y @ y, "jac": lambda y: -2 * y}],
                   options={"maxiter": 100, "ftol": 1e-13})
    y = np.asarray(res.x, dtype=float)
    if np.linalg.norm(y) > c:
        y *= c / np.linalg.norm(y)
    return _kkt_polish(fg, y, c, fg(y)[0])


def _kkt_polish(fg, y, c, best_val, iters: int = 8):
    """Newton on the interior or sphere KKT system with finite-difference Hessian."""
    for _ in range(iters):
        val, g = fg(y)
        h = 1e-7 * max(c, 1e-6)
        Hm = np.zeros((3, 3))
        for a in range(3):
            e = np.zeros(3); e[a] = h
            Hm[:, a] = (fg(y + e)[1] - fg(y - e)[1]) / (2 * h)
        Hm = 0.5 * (Hm + Hm.T)
        on_sphere = np.linalg.norm(y) >= c * (1 - 1e-9)
        if not on_sphere:
            try:
                y_new = y - np.linalg.solve(Hm, g)
            except np.linalg.LinAlgError:
                break
            if np.linalg.norm(y_new) > c:
                on_sphere = True
        if on_sphere:
            mu = max(0.0, -float(y @ g) / (2 * c * c))
            Jk = np.zeros((4, 4))
            Jk[:3, :3] = Hm + 2 * mu * np.eye(3)
            Jk[:3, 3] = 2 * y
            Jk[3, :3] = y
            rk = np.concatenate([g + 2 * mu * y, [0.5 * (y @ y - c * c)]])
            try:
                d = np.linalg.solve(Jk, -rk)
            except np.linalg.LinAlgError:
                break
            y_new = y + d[:3]
            if d[3] + mu < 0:
                break
            y_new *= c / max(np.linalg.norm(y_new), 1e-300)
        v_new = fg(y_new)[0]
        if v_new <= best_val + 1e-15 * (1 + abs(best_val)):
            moved = float(np.linalg.norm(y_new - y))
            y, best_val = y_new, v_new
            if moved <= 1e-15:
                break
        else:
            break
    return y, best_val


def stage0_best_response(game: Stage0Game, i: int, u: np.ndarray, starts: int = 8,
                         prox=None, local_starts: int = 2, newton_first: bool = False) -> Tuple[np.ndarray, float]:
    """Best response over the player's own ball: value screening on a grid of
    ``starts`` directions x 4 radii, local minimisation from the best points."""
    m = game.m
    c = float(m.caps0()[i])
    s = m.u_index(i)

    def fg(y):
        uu = u.copy(); uu[s] = y
        return game.value_grad(i, uu)

    def val(y):
        uu = u.copy(); uu[s] = y
        out = game.value(i, uu)
        if prox is not None:
            out += 0.5 * prox[0] * float((y - prox[1]) @ (y - prox[1]))
        return out

    inits = [u[s].copy()] if newton_first else [u[s].copy(), np.zeros(3)]
    if prox is not None and not newton_first:
        a = np.asarray(prox[1], dtype=float)
        inits.append(a if np.linalg.norm(a) <= c else a * (c / np.linalg.norm(a)))
    if starts and c > 1e-12:
        pts = [r * c * d for r in (0.25, 0.5, 0.75, 1.0) for d in _sphere_points(starts)]
        vals = [val(p) for p in pts]
        inits += [pts[k] for k in np.argsort(vals)[:local_starts]]
    best_y, best_v = None, np.inf
    for y0 in inits:
        y0 = np.asarray(y0, dtype=float)
        if np.linalg.norm(y0) > c:
            y0 = y0 * (c / np.linalg.norm(y0))
        y, val = _local_min_ball(fg, y0, c, prox, newton_first=newton_first)
        if best_y is None or val < best_v - 1e-15 * (1 + abs(best_v)):
            best_y, best_v = y, val
    return best_y, best_v


def solve_stage0_nash(game: Stage0Game, u_init: Optional[np.ndarray] = None, sweeps: int = 200) -> dict:
    n = game.n
    u = np.zeros(3 * n) if u_init is None else np.asarray(u_init, dtype=float).copy()
    history = []
    converged = False
    for sweep in range(sweeps):
        delta = 0.0
        for i in range(n):
            s = game.m.u_index(i)
            y, _ = stage0_best_response(game, i, u, starts=0 if sweep else 6)
            delta = max(delta, float(np.linalg.norm(y - u[s])))
            u[s] = y
        history.append(delta)
        if delta <= 1e-11:
            converged = True
            break
    return {"u": u, "converged": converged, "sweeps": len(history), "history": history}


def stage0_deviation_audit(game: Stage0Game, u: np.ndarray, grid: int = 26) -> dict:
    gains = {}
    worst = 0.0
    for i in range(game.n):
        base = game.value(i, u)
        y, val = stage0_best_response(game, i, u, starts=grid, local_starts=3)
        gain = max(0.0, base - val)
        gains[game.m.ids[i]] = {"gain": gain, "deviation": y.tolist(), "base_value": base}
        worst = max(worst, gain)
    return {"per_player": gains, "worst_gain": worst}


# ----------------------------------------------------------------- ADMM
def consensus_admm_nash(n: int, prox_br: Callable[[int, np.ndarray, float], np.ndarray], z0: np.ndarray,
                        rho: float, tol: float = 1e-12, maxit: int = 3000) -> dict:
    """Consensus ADMM NE seeking (complete graph).  Each agent keeps a copy of the
    joint action; its own block is a proximal best response, other blocks follow
    the consensus.  Fixed points are Nash equilibria of the identical game."""
    dim = len(z0)
    z = z0.copy()
    W = np.zeros((n, dim))
    Y = np.zeros((n, dim))
    hist = []
    converged = False
    for it in range(maxit):
        z_prev = z.copy()
        for i in range(n):
            a = z - W[i]
            Y[i] = a
            Y[i, 3 * i:3 * i + 3] = prox_br(i, a, rho)
        z = np.mean(Y + W, axis=0)
        W += Y - z
        r_p = float(np.max(np.abs(Y - z)))
        r_d = float(rho * np.max(np.abs(z - z_prev)))
        hist.append((r_p, r_d))
        if r_p <= tol and r_d <= tol:
            converged = True
            break
    return {"z": z, "converged": converged, "iterations": len(hist),
            "primal_residual": hist[-1][0] if hist else None, "dual_residual": hist[-1][1] if hist else None,
            "message_count": len(hist) * n * (n - 1)}


def admm_stage1(M, q, caps, rho: Optional[float] = None, **kw) -> dict:
    n = len(caps)
    if rho is None:
        rho = float(np.mean(np.diag(M)))

    def prox(i, a, rho):
        s = slice(3 * i, 3 * i + 3)
        P = M[s, s]
        F = M @ a + q
        r = F[s] - P @ a[s]
        return trust_region_ball(P + rho * np.eye(3), r - rho * a[s], caps[i])

    return consensus_admm_nash(n, prox, np.zeros(3 * n), rho, **kw)


def admm_stage0(game: Stage0Game, z0: np.ndarray, rho: Optional[float] = None, **kw) -> dict:
    n = game.n
    if rho is None:
        rho = float(np.mean([np.mean(np.diag(game.m.Qf[i][3 * i:3 * i + 3, 3 * i:3 * i + 3]))
                             for i in range(n)]))

    def prox(i, a, rho):
        y, _ = stage0_best_response(game, i, a, starts=0, prox=(rho, a[3 * i:3 * i + 3]),
                                    newton_first=True)
        return y

    return consensus_admm_nash(n, prox, z0, rho, **kw)


# ----------------------------------------------------------------- solve
@dataclass
class JointCFNResult:
    feedback_K_seq: Dict[str, List[np.ndarray]]
    planned_controls: Dict[str, np.ndarray]
    planned_states: Dict[str, np.ndarray]
    diagnostics: dict
    model: JointStageModel
    stage1_policy: dict


def active_set_summary(model: JointStageModel, u: np.ndarray, v: np.ndarray) -> Dict[str, dict]:
    out = {}
    caps0 = model.caps0()
    caps1 = model.caps1(u)
    for i, c in enumerate(model.ids):
        n0 = float(np.linalg.norm(u[3 * i:3 * i + 3]))
        n1 = float(np.linalg.norm(v[3 * i:3 * i + 3]))
        out[c] = {
            "stage0_norm": n0, "stage1_norm": n1, "cap0": float(caps0[i]), "cap1": float(caps1[i]),
            "stage0_pulse_saturated": bool(caps0[i] > 0 and n0 >= caps0[i] * (1 - 1e-9)),
            "stage1_cap_active": bool(caps1[i] > 0 and n1 >= caps1[i] * (1 - 1e-9)),
            "stage1_cap_is_fuel_limited": bool(model.fuel[i] - n0 < model.max_impulse[i]),
            "cumulative_fuel_active": bool(n0 + n1 >= model.fuel[i] * (1 - 1e-9)),
        }
    return out


def solve_joint_constrained_feedback_nash(game: GameProblem, *, with_admm: bool = True,
                                          u_init: Optional[np.ndarray] = None) -> JointCFNResult:
    model = extract_stage_model(game)
    n = model.n
    g0 = Stage0Game(model)
    st0 = solve_stage0_nash(g0, u_init)
    u = st0["u"]
    sol1, dx1, caps1 = g0.gamma1(u)
    v = sol1["v"]
    dv_dx, dv_dc = stage1_sensitivity(model.M, model.N, caps1, sol1)
    dev = stage0_deviation_audit(g0, u)
    s1_br = stage1_best_response_residual(model.M, model.N @ dx1 + model.q0, caps1, v)
    sep_ok = model.consistency["stage_separability_rel"] <= 1e-8
    certified = bool(st0["converged"] and sol1["ok"] and dev["worst_gain"] <= DEVIATION_GAIN_TOL
                     and float(np.max(s1_br)) <= NE_ACTION_TOL and sep_ok)
    admm = None
    if with_admm:
        a1 = admm_stage1(model.M, model.N @ dx1 + model.q0, caps1)
        a0 = admm_stage0(g0, u.copy() * 0.0)
        admm = {
            "stage1": {k: a1[k] for k in a1 if k != "z"} | {"max_diff_vs_central_mps": float(np.max(np.abs(a1["z"] - v)))},
            "stage0": {k: a0[k] for k in a0 if k != "z"} | {"max_diff_vs_central_mps": float(np.max(np.abs(a0["z"] - u)))},
        }
        admm["agrees_1e-6"] = bool(a1["converged"] and a0["converged"]
                                   and admm["stage1"]["max_diff_vs_central_mps"] <= 1e-6
                                   and admm["stage0"]["max_diff_vs_central_mps"] <= 1e-6)
    ids = model.ids
    planned = {c: np.stack([u[3 * i:3 * i + 3], v[3 * i:3 * i + 3]]) for i, c in enumerate(ids)}
    x1 = model.x1_free + model.Gamma0 @ u
    states = {}
    for i, c in enumerate(ids):
        A, B = game.model(c)
        s0 = model.x0[6 * i:6 * i + 6]
        s1 = x1[6 * i:6 * i + 6]
        states[c] = np.stack([s0, s1, A @ s1 + B @ v[3 * i:3 * i + 3]])
    K_seq = {c: [np.zeros((3, 6 * n)), -dv_dx[3 * i:3 * i + 3]] for i, c in enumerate(ids)}
    policy = {
        "definition": "gamma_1(x1,f1)=Nash equilibrium of stage-1 game F(v)=M v + N (x1 - x1_free) + q0 over ||v_i||<=min(max_impulse_i,f1_i)",
        "x1_nominal": x1, "f1_nominal": model.fuel - _block_norms(u), "v_nominal": v,
        "K1": -dv_dx, "dv_dcap": dv_dc, "active": list(sol1["active"]), "mu": sol1["mu"],
    }
    worst_pulse = max(float(np.max(_block_norms(u) / np.maximum(model.caps0(), 1e-12))), 0.0)
    diagnostics = {
        "algorithm": "joint_constrained_feedback_nash_h2",
        "solution_class": SOLUTION_CLASS,
        "solve_cert_version": VERSION,
        "feedback_nash_claim": certified,
        "converged": certified,
        "joint_feedback": True,
        "controls_within_caps": True,
        "max_control_utilization": worst_pulse,
        "stage0": {"converged": st0["converged"], "sweeps": st0["sweeps"], "history_tail": st0["history"][-3:]},
        "stage1": {"method": sol1["method"], "active": [ids[i] for i in sol1["active"]],
                   "br_residual_max": float(np.max(s1_br))},
        "unilateral_deviation_stage0": dev,
        "stage_model_consistency": model.consistency,
        "active_set": active_set_summary(model, u, v),
        "distributed_admm_same_problem": admm,
        "certificate_rejection_class": None if certified else "joint_cfn_not_certified",
        "convergence_reason": "joint_cfn_certified" if certified else "joint_cfn_rejected",
    }
    return JointCFNResult(feedback_K_seq=K_seq, planned_controls=planned, planned_states=states,
                          diagnostics=diagnostics, model=model, stage1_policy=policy)


def evaluate_stage1_policy(result: JointCFNResult, x1_live: np.ndarray, f1_live: np.ndarray) -> dict:
    """Execute gamma_1 at a live state: verified local chart when the predicted
    active set is unchanged, otherwise exact evaluation of the same stage-1 game."""
    m = result.model
    pol = result.stage1_policy
    dx = np.asarray(x1_live, dtype=float) - pol["x1_nominal"]
    df = np.asarray(f1_live, dtype=float) - pol["f1_nominal"]
    caps_live = np.clip(np.minimum(m.max_impulse, f1_live), 0.0, None)
    caps_nom = np.clip(np.minimum(m.max_impulse, pol["f1_nominal"]), 0.0, None)
    dcap = caps_live - caps_nom
    v_lin = pol["v_nominal"] - pol["K1"] @ dx + pol["dv_dcap"] @ dcap
    for i in pol["active"]:
        s = slice(3 * i, 3 * i + 3)
        nv = np.linalg.norm(v_lin[s])
        if nv > 1e-15:
            v_lin[s] *= caps_live[i] / nv
    inactive = [i for i in range(m.n) if i not in pol["active"]]
    chart_ok = all(np.linalg.norm(v_lin[3 * i:3 * i + 3]) <= caps_live[i] * (1 + 1e-12) for i in inactive)
    within = (float(np.max(np.abs(dx.reshape(-1, 6)[:, :3]))) <= 5.0
              and float(np.max(np.abs(dx.reshape(-1, 6)[:, 3:]))) <= 2e-3)
    q = m.N @ (pol["x1_nominal"] - m.x1_free + dx) + m.q0
    exact = stage1_nash(m.M, q, caps_live, v0=pol["v_nominal"])
    if exact["ok"] and set(exact["active"]) != set(pol["active"]):
        chart_ok = False
    use_chart = bool(chart_ok and within)
    v = v_lin if use_chart else exact["v"]
    return {"v": v, "mode": "verified_local_chart" if use_chart else "exact_policy_evaluation_same_stage1_game",
            "chart_vs_exact_mps": float(np.max(np.abs(v_lin - exact["v"]))) if exact["ok"] else None,
            "exact_ok": bool(exact["ok"]), "exact_active": list(exact["active"]), "caps": caps_live}


__all__ = [
    "VERSION", "SOLUTION_CLASS", "JointStageModel", "JointCFNResult", "extract_stage_model",
    "stage1_nash", "stage1_sensitivity", "stage1_best_response_residual", "trust_region_ball",
    "Stage0Game", "solve_stage0_nash", "stage0_deviation_audit", "admm_stage1", "admm_stage0",
    "solve_joint_constrained_feedback_nash", "evaluate_stage1_policy", "supports_joint_quadratic",
    "active_set_summary",
]
