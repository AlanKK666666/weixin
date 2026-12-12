"""Convex local QP with impulse balls and frozen obstacle half-spaces.

Independent KKT residuals describe this local convex problem only. Failure
of a conservative half-space does not prove the nonlinear mission infeasible.
"""
import numpy as np
from scipy.optimize import minimize, nnls
from .ball_qp import solve_ball_qp


def solve_affine_ball_qp(H, g, *, cap, horizon, rows, bounds, tolerance_m=1e-6, max_iter=100):
    H, g = np.asarray(H, float), np.asarray(g, float)
    C = np.asarray(rows, float).reshape(-1, horizon*3)
    b = np.asarray(bounds, float).reshape(-1)
    if len(C) != len(b) or not np.isfinite(C).all() or not np.isfinite(b).all():
        raise ValueError("Finite matching half-space rows required")
    u, base = solve_ball_qp(H, g, cap=cap, horizon=horizon)
    if not len(C):
        return u, base
    margin = C @ u.ravel() - b
    if np.min(margin) >= -tolerance_m:
        return u, dict(base, affine_constraints=len(b), affine_violation_m=max(0.,-float(np.min(margin))))
    support = cap*np.linalg.norm(C.reshape(-1, horizon, 3), axis=2).sum(axis=1)
    impossible = bool(np.any(b-support > tolerance_m))
    if cap <= 0 or impossible:
        return u, dict(base, converged=False, affine_constraints=len(b),
            affine_violation_m=max(0.,-float(np.min(margin))),
            local_halfspace_infeasible=True, nonlinear_infeasibility_claimed=False)
    scale = max(np.linalg.norm(H,2)*cap*cap, np.linalg.norm(g)*cap, 1e-30)
    Q, q = H*cap*cap/scale, g*cap/scale
    row_scale = np.maximum(np.linalg.norm(C,axis=1)*cap, 1e-8)
    A, d = C*cap/row_scale[:,None], b/row_scale
    def ball_jac(v):
        jac = np.zeros((horizon, horizon*3))
        for k in range(horizon):
            jac[k,3*k:3*k+3] = -2*v[3*k:3*k+3]
        return jac
    result = minimize(lambda v:.5*float(v@Q@v)+float(q@v), u.ravel()/cap,
        jac=lambda v:Q@v+q, method="SLSQP", constraints=[
            dict(type="ineq",fun=lambda v:A@v-d,jac=lambda v:A),
            dict(type="ineq",fun=lambda v:1-np.sum(v.reshape(-1,3)**2,axis=1),jac=ball_jac)],
        options=dict(maxiter=max_iter,ftol=1e-12))
    v = np.asarray(result.x)
    # Never silently clip after the solve: that can destroy affine feasibility.
    affine_slack = A@v-d
    ball_slack = 1-np.sum(v.reshape(-1,3)**2,axis=1)
    J = np.vstack([A,ball_jac(v)])
    slack = np.r_[affine_slack,ball_slack]
    active = slack < 1e-5
    grad = Q@v+q
    if active.any():
        multipliers, _ = nnls(J[active].T,grad,maxiter=max(100,20*int(active.sum())))
        stationarity = float(np.linalg.norm(grad-J[active].T@multipliers))
        complementarity = float(np.max(np.abs(slack[active]*multipliers), initial=0.))
    else:
        stationarity, complementarity = float(np.linalg.norm(grad)), 0.
    out = cap*v.reshape(horizon,3)
    affine_violation = max(0.,-float(np.min(C@out.ravel()-b)))
    ball_violation = max(0.,float(np.max(np.linalg.norm(out,axis=1)))-cap)
    feasible = affine_violation <= tolerance_m and ball_violation <= 1e-9
    return out, dict(converged=bool(feasible and stationarity<=1e-6 and complementarity<=1e-6),
        method="convex_affine_ball_qp_slsqp_independent_kkt", affine_constraints=len(b),
        affine_violation_m=affine_violation, constraint_violation=ball_violation,
        normalized_kkt_residual=max(stationarity,complementarity), feasible=feasible,
        local_halfspace_infeasible=False, solver_success=bool(result.success),
        solver_message=str(result.message), iterations=int(result.nit))
