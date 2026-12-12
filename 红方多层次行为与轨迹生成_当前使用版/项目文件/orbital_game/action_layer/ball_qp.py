"""Convex horizon-coupled quadratic minimisation over impulse balls.

Unlike clipping the unconstrained minimiser, this solves the constrained
problem.  The dual has one nonnegative multiplier per three-vector.  Residuals
are independently recomputed from the returned *feasible* primal solution.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def project_balls(x: np.ndarray, radius: float) -> np.ndarray:
    vectors = np.asarray(x, dtype=float).reshape(-1, 3)
    if radius < 0 or not np.isfinite(radius):
        raise ValueError("impulse radius must be finite and nonnegative")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors * np.minimum(1.0, radius / np.maximum(norms, 1e-300))


def solve_ball_qp(Hmat, gradient, *, cap: float, horizon: int,
                  u0=None, max_iter: int = 300) -> tuple[np.ndarray, dict]:
    """Minimise .5 u.T H u + g.T u subject to ||u[k]|| <= cap.

    The objective is scaled, not the constraints.  Certification uses a
    dimensionless primal/dual gap and projected gradient on unit balls;
    unscaled objective and projected-gradient residual are also returned.
    """
    dim = int(horizon) * 3
    H = np.asarray(Hmat, dtype=float).reshape(dim, dim)
    g = np.asarray(gradient, dtype=float).reshape(dim)
    if horizon < 1 or not np.isfinite(H).all() or not np.isfinite(g).all():
        raise ValueError("finite nonempty quadratic required")
    if not np.allclose(H, H.T, rtol=1e-10, atol=1e-12):
        raise ValueError("quadratic Hessian must be symmetric")
    H = (H + H.T) * .5
    if cap < 0 or not np.isfinite(cap):
        raise ValueError("cap must be finite and nonnegative")
    if cap == 0:
        return np.zeros((horizon, 3)), {
            "converged": True, "method": "zero_radius_singleton",
            "pg_residual": 0.0, "normalized_pg_residual": 0.0,
            "normalized_duality_gap": 0.0, "objective": 0.0,
            "constraint_violation": 0.0, "iterations": 0,
        }
    if float(np.linalg.eigvalsh(H)[0]) <= 0:
        raise ValueError("ball QP requires a positive-definite Hessian")
    # v = u / cap; retain all horizon cross-coupling terms.
    scale = max(float(np.linalg.norm(H, 2) * cap**2),
                float(np.linalg.norm(g) * cap), 1e-30)
    A, b = H * cap**2 / scale, g * cap / scale

    def dual(lam):
        K = A + np.diag(np.repeat(lam, 3))
        v = np.linalg.solve(K, -b)
        value = -.5 * float(b @ v) + .5 * float(np.sum(lam))
        jac = .5 * (1.0 - np.sum(v.reshape(-1, 3)**2, axis=1))
        return value, jac

    unconstrained = np.linalg.solve(A, -b)
    if np.max(np.linalg.norm(unconstrained.reshape(-1, 3), axis=1)) <= 1:
        lam = np.zeros(horizon)
        iterations = 0
        v = unconstrained
    else:
        # Positive initial diagonal avoids a nearly singular unconstrained
        # system when state tracking greatly outweighs control effort.
        initial = np.maximum(np.linalg.norm(b.reshape(-1, 3), axis=1), 1e-8)
        result = minimize(dual, initial, jac=True, method="L-BFGS-B",
                          bounds=[(0.0, None)] * horizon,
                          options={"maxiter": max_iter, "ftol": 1e-15,
                                   "gtol": 1e-11, "maxls": 50})
        lam = np.maximum(result.x, 0.0)
        iterations = int(result.nit)
        v = np.linalg.solve(A + np.diag(np.repeat(lam, 3)), -b)
    v = project_balls(v, 1.0).reshape(-1)
    grad_v = A @ v + b
    pg = float(np.linalg.norm(project_balls(v - grad_v, 1.0).reshape(-1) - v))
    primal = .5 * float(v @ A @ v) + float(b @ v)
    dual_lower = -float(dual(lam)[0])
    gap = max(0.0, primal - dual_lower)
    # A primal polish is only needed for ill-conditioned dual termination.
    if pg > 1e-7 or gap > 1e-8:
        constraints = {"type": "ineq",
                       "fun": lambda x: 1 - np.sum(x.reshape(-1, 3)**2, axis=1),
                       "jac": lambda x: np.vstack([
                           np.r_[np.zeros(3*k), -2*x[3*k:3*k+3],
                                 np.zeros(dim-3*k-3)] for k in range(horizon)])}
        polished = minimize(lambda x: .5*float(x @ A @ x)+float(b @ x), v,
                             jac=lambda x: A @ x+b, method="SLSQP",
                             constraints=constraints,
                             options={"maxiter": max_iter, "ftol": 1e-13})
        candidate = project_balls(polished.x, 1.0).reshape(-1)
        candidate_obj = .5*float(candidate @ A @ candidate)+float(b @ candidate)
        if candidate_obj < primal:
            v, primal = candidate, candidate_obj
        iterations += int(polished.nit)
        pg = float(np.linalg.norm(project_balls(v-(A @ v+b), 1).reshape(-1)-v))
        gap = max(0.0, primal-dual_lower)
    u = cap * v
    raw_pg = float(np.linalg.norm(project_balls(u-(H @ u+g), cap).reshape(-1)-u))
    violation = max(0.0, float(np.max(np.linalg.norm(u.reshape(-1, 3), axis=1)))-cap)
    return u.reshape(horizon, 3), {
        "converged": bool(pg <= 1e-7 and gap <= 1e-8 and violation <= 1e-12),
        "method": "convex_ball_qp_dual_with_primal_certificate",
        "pg_residual": raw_pg, "normalized_pg_residual": pg,
        "normalized_duality_gap": gap, "objective_scale": scale,
        "objective": .5*float(u @ H @ u)+float(g @ u),
        "constraint_violation": violation, "iterations": iterations,
    }
