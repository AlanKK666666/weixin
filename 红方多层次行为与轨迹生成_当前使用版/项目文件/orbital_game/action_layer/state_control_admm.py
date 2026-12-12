"""Actual state/control splitting for a frozen, cooperative red trajectory QP.

The state set uses fixed-normal halfspaces, never exterior-of-ball constraints.
Local dynamics remain affine equalities; Z and W are projected copies, with
scaled duals Y and G. This is not a red/blue Nash or covariance optimizer.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import block_diag, cho_factor, cho_solve
from scipy.optimize import minimize, nnls


def project_impulse_budget(controls, cap, fuel):
    """Euclidean projection onto per-pulse balls intersected with total fuel."""
    values = np.asarray(controls, dtype=float)
    radii = np.linalg.norm(values, axis=1)
    cap, fuel = max(0., float(cap)), max(0., float(fuel))
    lengths = np.minimum(radii, cap)
    if lengths.sum() > fuel:
        lo, hi = 0., float(radii.max(initial=0.))
        for _ in range(70):
            mid = (lo + hi) / 2
            if np.minimum(cap, np.maximum(radii-mid, 0.)).sum() > fuel:
                lo = mid
            else:
                hi = mid
        lengths = np.minimum(cap, np.maximum(radii-hi, 0.))
    return values * np.divide(lengths, radii, out=np.zeros_like(radii), where=radii > 0)[:, None]


@dataclass
class Halfspace:
    indices: np.ndarray
    normal: np.ndarray  # unit length in scaled state coordinates
    bound: float
    label: str


def project_state_set(values, planes, balls, *, tol=1e-11, max_iter=1000):
    """Dykstra projection; each separation operation reads only its endpoints.

    The scheduler is in-process, not a validated asynchronous network protocol.
    Corrections are reset for each *new* projection input, not carried as duals
    between different Euclidean projection problems.
    """
    out = np.asarray(values, dtype=float).copy()
    corrections = np.zeros(len(planes))
    ball_corrections = [np.zeros(3) for _ in balls]
    for iteration in range(max_iter):
        previous = out.copy()
        correction_change = 0.
        for j, plane in enumerate(planes):
            q = out[plane.indices] + corrections[j] * plane.normal
            delta = max(0., plane.bound-float(plane.normal @ q))
            out[plane.indices] = q + delta * plane.normal
            correction_change = max(correction_change, abs(corrections[j]+delta))
            corrections[j] = -delta
        for j, (indices, radius) in enumerate(balls):
            q = out[indices] + ball_corrections[j]
            projected = q * min(1., radius / max(float(np.linalg.norm(q)), 1e-300))
            new_correction = q-projected
            correction_change = max(correction_change, float(np.linalg.norm(new_correction-ball_corrections[j])))
            ball_corrections[j] = new_correction
            out[indices] = projected
        violation = max([0.] + [p.bound-float(p.normal @ out[p.indices]) for p in planes]
                        + [float(np.linalg.norm(out[ix]))-r for ix, r in balls])
        if max(float(np.linalg.norm(out-previous)), correction_change, violation) <= tol:
            return out, True, iteration+1
    return out, False, max_iter


class FrozenStateControlProblem:
    """One fixed affine model and one fixed set of separating normals.

    X = b + M U uses the affine offset f(xbar,ubar)-A*xbar-B*ubar.
    Coordinates are whitened by the positive tracking/effort weights. The
    objective is .5||X-reference||² + .5||D_u U||²
    + .5||D_seed(U_0-u_behavior)||² in these coordinates.
    """
    def __init__(self, game, config, nominal, *, split_unconstrained_velocity=False):
        from .controller import _linearize_step
        self.game, self.config = game, config
        if not game.players or any(p.team != "red" or p.escape_w != 0 for p in game.players):
            raise ValueError("state_control splitting currently supports cooperative red players only")
        if game.control_effort_w <= 0 or game.velocity_track_w <= 0 or any(p.track_w <= 0 for p in game.players):
            raise ValueError("state_control splitting needs positive tracking and effort weights")
        self.h = game.horizon
        self.width, self.xwidth = 3*self.h, 6*self.h
        self.M, self.b, self.ref, self.dx, self.du = [], [], [], [], []
        self.seed_vector = np.zeros(len(game.players)*self.width, dtype=float)
        self.seed_weights = np.zeros(len(game.players)*self.width, dtype=float)
        self.nominal_states = game.rollout_all(nominal)
        pos_scale = max(float(game.safety_distance), 1.)
        velocity_scale = max(max(p.max_impulse for p in game.players), .1)
        self.planes, self.balls = [], []
        for i, p in enumerate(game.players):
            dx = np.tile(np.sqrt([p.track_w/pos_scale**2]*3 + [game.velocity_track_w/velocity_scale**2]*3), self.h)
            du = np.sqrt(game.control_effort_w) / max(p.max_impulse, .1)
            b, matrix = np.asarray(p.state).copy(), np.zeros((6, self.width))
            offsets, matrices = [], []
            A, B = game.model(p.id)
            xs = self.nominal_states[p.id]
            for k in range(self.h):
                ak, bk = _linearize_step(xs[k], nominal[p.id][k], A, B,
                    dynamics=str(game.optimization_dynamics or game.dynamics_backend),
                    dt=game.dt, n_mean=game.n_mean, perturbation=game.perturbation,
                    step_index=k, twobody_linearize_with_cw=config.twobody_linearize_with_cw)
                offset = xs[k+1] - ak @ xs[k] - bk @ nominal[p.id][k]
                b = ak @ b + offset
                matrix = ak @ matrix
                matrix[:, 3*k:3*k+3] += bk
                offsets.append(b.copy())
                matrices.append(matrix.copy())
            self.b.append(np.concatenate(offsets)*dx)
            self.M.append(np.vstack(matrices)*dx[:, None])
            reference = np.asarray(game.references[p.id], dtype=float)
            if reference.shape != (self.h+1, 6):
                raise ValueError("reference must include initial state and every horizon step")
            self.ref.append(reference[1:].reshape(-1)*dx)
            self.dx.append(dx)
            self.du.append(du)
            rule = np.asarray(game.rule_actions.get(p.id, np.zeros(3)), dtype=float).reshape(3)
            cap = max(0., min(float(p.max_impulse), float(p.fuel)))
            rule_norm = float(np.linalg.norm(rule))
            if rule_norm > cap:
                rule = rule * (cap / max(rule_norm, 1e-300))
            seed_slice = slice(i*self.width, i*self.width+3)
            seed_coefficient = max(0., float(config.behavior_seed_w)) / max(float(p.max_impulse), .1)**2
            self.seed_vector[seed_slice] = rule
            self.seed_weights[seed_slice] = seed_coefficient
            for k in range(self.h):
                ix = np.arange(i*self.xwidth+6*k, i*self.xwidth+6*k+3)
                if np.isfinite(game.max_range):
                    self.balls.append((ix, max(0., game.max_range)*dx[6*k]))
        self.edge_pairs = [(i, j) for i, a in enumerate(game.players)
            for j, b in enumerate(game.players) if i < j and
            (b.id in game.comm_graph.get(a.id, ()) or a.id in game.comm_graph.get(b.id, ()))]
        for i, j in self.edge_pairs:
            a, b = game.players[i], game.players[j]
            for k in range(self.h):
                delta = self.nominal_states[a.id][k+1, :3]-self.nominal_states[b.id][k+1, :3]
                normal = self._direction(delta)
                ix = np.r_[np.arange(i*self.xwidth+6*k, i*self.xwidth+6*k+3),
                           np.arange(j*self.xwidth+6*k, j*self.xwidth+6*k+3)]
                row = np.r_[normal/self.dx[i][6*k], -normal/self.dx[j][6*k]]
                self._plane(ix, row, game.safety_distance*config.execution_keepout_scale, f"edge:{a.id}:{b.id}:{k+1}")
        for i, p in enumerate(game.players):
            for name, track in game.fixed_opponent_trajectories.items():
                for k in range(self.h):
                    center = np.asarray(track[min(k+1, len(track)-1), :3])
                    normal = self._direction(self.nominal_states[p.id][k+1, :3]-center)
                    ix = np.arange(i*self.xwidth+6*k, i*self.xwidth+6*k+3)
                    self._plane(ix, normal/self.dx[i][6*k],
                        game.opponent_clearance*config.execution_keepout_scale + normal @ center,
                        f"fixed:{p.id}:{name}:{k+1}")
        self.matrix = block_diag(*self.M)
        self.offset = np.concatenate(self.b)
        self.reference = np.concatenate(self.ref)
        self.du_vector = np.repeat(self.du, self.width)
        # C_x has position constraints only. Free velocity copies can be
        # eliminated analytically from the splitting (not from the objective).
        # Keeping them would add a pointless proximal term, severely slowing
        # high velocity-tracking weights. The frozen primal problem is identical.
        self.split_unconstrained_velocity = split_unconstrained_velocity
        self.hessian = (
            self.matrix.T @ self.matrix
            + np.diag(self.du_vector**2 + self.seed_weights)
        )
        self.gradient0 = (
            self.matrix.T @ (self.offset-self.reference)
            - self.seed_weights*self.seed_vector
        )
        self.infeasibility_bounds = []
        self.redundancy_bounds = []
        retained_planes = []
        for plane in self.planes:
            row = plane.normal @ self.matrix[plane.indices]
            support = sum(p.max_impulse*float(np.linalg.norm(row[i*self.width:(i+1)*self.width].reshape(self.h, 3), axis=1).sum()) for i,p in enumerate(game.players))
            required = plane.bound-float(plane.normal @ self.offset[plane.indices])
            if required > support+1e-10:
                self.infeasibility_bounds.append(dict(constraint=plane.label, required=required, upper_bound=support,
                    scope="this_fixed_halfspace_and_impulse_balls_only"))
            if config.split_eliminate_redundant and required < -support-1e-9:
                self.redundancy_bounds.append(dict(constraint=plane.label, required=required,
                    minimum_reachable=-support, proof="linear_support_over_all_impulse_balls"))
            else:
                retained_planes.append(plane)
        self.planes = retained_planes
        retained_balls=[]
        for indices,radius in self.balls:
            upper=float(np.linalg.norm(self.offset[indices]))
            for i,p in enumerate(game.players):
                for k in range(self.h):
                    block=self.matrix[np.ix_(indices,np.arange(i*self.width+3*k,i*self.width+3*k+3))]
                    upper += p.max_impulse*float(np.linalg.norm(block,ord=2))
            if config.split_eliminate_redundant and upper < radius-1e-9:
                self.redundancy_bounds.append(dict(constraint="range:"+str(indices[0]),
                    reachable_norm_upper=upper,radius=radius,proof="triangle_and_spectral_norm_bound"))
            else:
                retained_balls.append((indices,radius))
        self.balls=retained_balls
        if split_unconstrained_velocity:
            mask=np.ones(len(self.offset))
        elif not config.split_eliminate_redundant:
            mask=np.tile([1.,1.,1.,0.,0.,0.],self.h*len(game.players))
        else:
            mask=np.zeros(len(self.offset))
            for plane in self.planes:
                mask[plane.indices[np.abs(plane.normal)>0]]=1.
            for indices,_ in self.balls:
                mask[indices]=1.
        self.split_M=[m*mask[i*self.xwidth:(i+1)*self.xwidth,None] for i,m in enumerate(self.M)]
        self.split_matrix=block_diag(*self.split_M)
        self.split_mask=mask

    @staticmethod
    def _direction(delta):
        norm = float(np.linalg.norm(delta))
        # Coincident nominal positions do not define a supporting direction.
        if norm < 1e-10:
            raise ValueError("coincident nominal positions: no separation linearization")
        return delta/norm

    def _plane(self, ix, row, bound, label):
        norm = float(np.linalg.norm(row))
        self.planes.append(Halfspace(ix, row/norm, float(bound)/norm, label))

    def objective(self, u):
        error = self.offset+self.matrix @ u-self.reference
        seed_error = u-self.seed_vector
        return .5*float(
            error @ error
            + (self.du_vector*u) @ (self.du_vector*u)
            + self.seed_weights @ (seed_error*seed_error)
        )

    def project_controls(self, u):
        blocks = np.asarray(u).reshape(len(self.game.players), self.h, 3)
        return np.concatenate([project_impulse_budget(v, p.max_impulse, p.fuel).reshape(-1)
                               for p, v in zip(self.game.players, blocks)])

    def inequalities(self, u, jac=False):
        """Concave g(U)>=0 and its (super)gradient for the *same* convex model."""
        x = self.offset+self.matrix @ u
        vals, rows = [], []
        for p in self.planes:
            vals.append(float(p.normal @ x[p.indices])-p.bound)
            rows.append(p.normal @ self.matrix[p.indices])
        for indices, radius in self.balls:
            norm = float(np.linalg.norm(x[indices]))
            vals.append(radius-norm)
            rows.append(-(x[indices]/max(norm, 1e-300)) @ self.matrix[indices])
        for i, p in enumerate(self.game.players):
            block = u[i*self.width:(i+1)*self.width].reshape(self.h, 3)
            norms = np.linalg.norm(block, axis=1)
            unit = np.divide(block, norms[:, None], out=np.zeros_like(block), where=norms[:, None] > 0)
            for k in range(self.h):
                row = np.zeros(len(u)); row[i*self.width+k*3:i*self.width+k*3+3] = -unit[k]
                vals.append(p.max_impulse-norms[k]); rows.append(row)
            row = np.zeros(len(u)); row[i*self.width:(i+1)*self.width] = -unit.reshape(-1)
            vals.append(p.fuel-float(norms.sum())); rows.append(row)
        return np.asarray(rows) if jac else np.asarray(vals)

    def feasibility(self, u):
        # Physical distance residuals, independent of the scaled ADMM tolerances.
        x = (self.offset+self.matrix @ u).reshape(len(self.game.players), self.xwidth)
        states = {p.id: np.vstack((p.state, (x[i]/self.dx[i]).reshape(self.h, 6)))
                  for i, p in enumerate(self.game.players)}
        violations = physical_violations(self.game, self.config, states, self.game.unpack_controls(u))
        # Halfspaces are a conservative subset of geometric clearance.
        halfspace_violation = 0.
        flat = x.reshape(-1)
        for plane in self.planes:
            # Convert whitened residual back to metres by the physical row norm.
            scale = np.concatenate(self.dx)[plane.indices]
            norm = np.linalg.norm(plane.normal*scale)
            # A pair's unnormalised physical row has norm sqrt(2).
            norm /= np.sqrt(2.) if plane.label.startswith("edge:") else 1.
            halfspace_violation = max(halfspace_violation, (plane.bound-plane.normal @ flat[plane.indices])/norm)
        violations["halfspace_m"] = float(halfspace_violation)
        return violations

    def solve(self, initial, *, freeze_duals=False, warm_duals=None, warm_shift=1):
        if self.config.split_state_projection=="constraint_endpoints" and not self.split_unconstrained_velocity:
            from .endpoint_admm import solve_endpoint_copies
            return solve_endpoint_copies(self,initial,freeze_duals=freeze_duals,warm_duals=warm_duals,warm_shift=warm_shift)
        cfg = self.config
        u = self.project_controls(initial)
        z, projection_ok, _ = project_state_set(self.offset+self.matrix @ u, self.planes, self.balls)
        w = self.du_vector*u
        y, g = np.zeros_like(z), np.zeros_like(w)
        rho = cfg.split_admm_rho
        warm_ids=[]
        if cfg.split_warm_duals and warm_duals and warm_duals.get("horizon")==self.h and warm_duals.get("dt")==self.game.dt:
            prior_rho=float(warm_duals.get("rho",rho))
            if np.isfinite(prior_rho) and 1e-4<=prior_rho<=1e4:
                rho=prior_rho
                for i,p in enumerate(self.game.players):
                    sy=np.asarray(warm_duals.get("state_multipliers",{}).get(p.id,[]),dtype=float)
                    sg=np.asarray(warm_duals.get("control_multipliers",{}).get(p.id,[]),dtype=float)
                    if sy.shape!=(self.h,6) or sg.shape!=(self.h,3) or not np.all(np.isfinite(sy)) or not np.all(np.isfinite(sg)):
                        continue
                    if warm_shift:
                        sy=np.vstack((sy[1:],sy[-1:]));sg=np.vstack((sg[1:],sg[-1:]))
                    sx,su=slice(i*self.xwidth,(i+1)*self.xwidth),slice(i*self.width,(i+1)*self.width)
                    y[sx]=sy.reshape(-1)/(rho*self.dx[i])*self.split_mask[sx]
                    g[su]=sg.reshape(-1)/(rho*self.du[i])
                    warm_ids.append(p.id)
        if not warm_ids:
            rho=cfg.split_admm_rho
        history, factors = [], None
        projection_failures = 0
        converged = False
        for iteration in range(1 if self.infeasibility_bounds else cfg.split_admm_max_iter):
            if factors is None:
                factors = []
                for i, (m, s, d) in enumerate(zip(self.M, self.split_M, self.du)):
                    su = slice(i*self.width, (i+1)*self.width)
                    factors.append(cho_factor(
                        m.T @ m
                        + rho*(s.T @ s)
                        + (1+rho)*d*d*np.eye(self.width)
                        + np.diag(self.seed_weights[su])
                    ))
            for i, (m, s, b, ref, d) in enumerate(zip(self.M, self.split_M, self.b, self.ref, self.du)):
                sx, su = slice(i*self.xwidth, (i+1)*self.xwidth), slice(i*self.width, (i+1)*self.width)
                rhs = (
                    m.T @ (ref-b)
                    + rho*s.T @ (z[sx]-y[sx]-b)
                    + rho*d*(w[su]-g[su])
                    + self.seed_weights[su]*self.seed_vector[su]
                )
                u[su] = cho_solve(factors[i], rhs)
            x = self.offset+self.matrix @ u
            old_z, old_w = z.copy(), w.copy()
            alpha=cfg.split_over_relaxation
            x_hat=x+(alpha-1)*self.split_mask*(x-old_z)
            u_hat=alpha*self.du_vector*u+(1-alpha)*old_w
            z, projection_ok, projection_iterations = project_state_set(x_hat+y, self.planes, self.balls)
            projection_failures += int(not projection_ok)
            w = self.du_vector*self.project_controls((u_hat+g)/self.du_vector)
            # Convergence checks use the original equalities, not the relaxed
            # quantities used to accelerate the projection and dual updates.
            rx, ru = self.split_mask*(x-z), self.du_vector*u-w
            if not freeze_duals:
                y += self.split_mask*(x_hat-z); g += u_hat-w
            primal = float(np.linalg.norm(np.r_[rx, ru]))
            dual = float(rho*np.linalg.norm(self.split_matrix.T @ (z-old_z)+self.du_vector*(w-old_w)))
            executed = w/self.du_vector
            feasible = self.feasibility(executed)
            distance_violation = max(feasible["separation_m"], feasible["boundary_m"], feasible["halfspace_m"])
            physical_ok = distance_violation <= cfg.safety_feasibility_tol_m and max(feasible["impulse_mps"], feasible["fuel_mps"]) <= 1e-10
            audit_precision = distance_violation <= min(cfg.safety_feasibility_tol_m, 1e-9)
            if iteration < 5 or (iteration+1) % 25 == 0:
                history.append(dict(iteration=iteration+1, primal=primal, dual=dual,
                    state_residual=float(np.linalg.norm(rx)), control_residual=float(np.linalg.norm(ru)),
                    state_dual_norm=float(np.linalg.norm(y)), control_dual_norm=float(np.linalg.norm(g)),
                    rho=rho, physical=feasible, projection_iterations=projection_iterations))
            converged = bool(max(primal, dual) <= cfg.split_admm_tol and projection_ok and physical_ok and not self.infeasibility_bounds)
            # Polishing for an optional lower-bound comparison does not redefine
            # physical feasibility or force runtime guidance to rewrite a safe,
            # converged plan at 1e-8 m when execution accepts 1e-6 m.
            if converged and (not cfg.enable_centralized_audit or audit_precision):
                break
            if (iteration+1) % 25 == 0 and cfg.relative_admm_adaptive_rho:
                balance=cfg.split_residual_balance
                new_rho = np.clip(rho*(2 if primal > balance*dual else .5 if dual > balance*primal else 1), 1e-4, 1e4)
                if new_rho != rho:
                    y *= rho/new_rho; g *= rho/new_rho; rho = float(new_rho); factors = None
        warm_payload=dict(horizon=self.h,dt=self.game.dt,rho=rho,previous_converged=converged,
            state_multipliers={p.id:(rho*y[i*self.xwidth:(i+1)*self.xwidth]*self.dx[i]).reshape(self.h,6).copy() for i,p in enumerate(self.game.players)},
            control_multipliers={p.id:(rho*g[i*self.width:(i+1)*self.width]*self.du[i]).reshape(self.h,3).copy() for i,p in enumerate(self.game.players)})
        return executed, dict(converged=converged, constraints_feasible=physical_ok,
            warm_start_ids=warm_ids,warm_start_previous_converged=warm_duals.get("previous_converged") if warm_duals else None,
            warm_start_state_control=warm_payload,
            iterations=iteration+1, primal_residual=primal, dual_residual=dual,
            state_split_residual=float(np.linalg.norm(rx)), control_split_residual=float(np.linalg.norm(ru)),
            state_dual_norm=float(np.linalg.norm(y)), control_dual_norm=float(np.linalg.norm(g)),
            scaled_state_dual=y.copy(), scaled_control_dual=g.copy(), final_rho=rho,
            state_projection_converged=projection_ok, projection_failures=projection_failures,
            audit_precision_reached=audit_precision,
            physical_violations=feasible, residual_history=history,
            infeasibility_bounds=self.infeasibility_bounds,
            redundancy_bounds=self.redundancy_bounds,
            projected_state_coordinates=int(np.count_nonzero(np.linalg.norm(self.split_matrix,axis=1))),
            state_control_formulation_version=6, over_relaxation=alpha,residual_balance=cfg.split_residual_balance,
            eliminated_unconstrained_velocity_copies=not self.split_unconstrained_velocity,
            state_auxiliary_scaled=z.reshape(len(self.game.players), self.h, 6),
            state_auxiliary={p.id:(z[i*self.xwidth:(i+1)*self.xwidth]/self.dx[i]).reshape(self.h,6) for i,p in enumerate(self.game.players)},
            control_auxiliary=(w/self.du_vector).reshape(len(self.game.players), self.h, 3),
            primal_control=u.reshape(len(self.game.players), self.h, 3).copy())

    def centralized_audit(self, distributed):
        # Separate SLSQP solve. Returned actions never use this optimizer's U.
        if self.infeasibility_bounds:
            return dict(audit_performed=False, status="certified_infeasible_frozen_halfspace",
                infeasibility_bounds=self.infeasibility_bounds, reference_proves_convex_optimum=False)
        # Nondimensionalize only the independent audit's coordinates. The
        # original physical objective and feasible set are unchanged. Raw m/s
        # variables plus large tracking constants caused SLSQP false failures.
        scale=np.repeat([max(p.max_impulse,1e-3) for p in self.game.players],self.width)
        hn=self.hessian*scale[:,None]*scale[None,:]
        gn=self.gradient0*scale
        objective_scale=max(1.,float(np.linalg.norm(hn,ord=np.inf)),float(np.linalg.norm(gn,ord=np.inf)))
        zero=np.zeros_like(distributed)
        constraint_scale=np.maximum(1e-3,np.maximum(np.abs(self.inequalities(zero)),
            np.linalg.norm(self.inequalities(zero,jac=True)*scale[None,:],axis=1)))
        box=np.repeat([p.max_impulse/max(p.max_impulse,1e-3) for p in self.game.players],self.width)
        result = minimize(lambda v:(.5*float(v@hn@v)+float(gn@v))/objective_scale,zero,
            jac=lambda v:(hn@v+gn)/objective_scale, method="SLSQP",bounds=list(zip(-box,box)),
            constraints={"type":"ineq","fun":lambda v:self.inequalities(scale*v)/constraint_scale,
                         "jac":lambda v:self.inequalities(scale*v,jac=True)*scale[None,:]/constraint_scale[:,None]},
            options={"maxiter":2000,"ftol":1e-13})
        u = scale*result.x
        values, jacobian = self.inequalities(u), self.inequalities(u, jac=True)
        gradient = self.hessian @ u+self.gradient0
        active = values < 1e-6
        multipliers = np.zeros_like(values)
        if np.any(active):
            multipliers[active] = nnls(jacobian[active].T, gradient, maxiter=max(1000, 30*int(active.sum())))[0]
        stationarity = gradient-jacobian.T @ multipliers
        strong_convexity = float(np.min(self.du_vector**2))
        # L(U,lambda) is strongly convex for every lambda>=0. Its tangent plus
        # m/2||delta||² gives a global lower bound, even if SLSQP reports failure.
        lower = self.objective(u)-float(multipliers @ values)-float(stationarity @ stationarity)/(2*strong_convexity)
        dist_v, central_v = self.feasibility(distributed), self.feasibility(u)
        raw_gap = self.objective(distributed)-lower
        gap_bound = max(0., raw_gap)
        feasible = max(dist_v["separation_m"], dist_v["boundary_m"], dist_v["halfspace_m"]) <= self.config.safety_feasibility_tol_m and max(dist_v["impulse_mps"], dist_v["fuel_mps"]) <= 1e-10
        distributed_stationarity = self.hessian @ distributed+self.gradient0-self.inequalities(distributed, jac=True).T @ multipliers
        return dict(audit_performed=True, solver_success=bool(result.success), solver_message=str(result.message),
            audit_coordinates="dimensionless_impulse_with_positive_objective_and_row_scaling",
            certificate_method="nonnegative_lagrangian_strong_convexity_lower_bound",
            central_primal_feasible=bool(max(central_v["separation_m"],central_v["boundary_m"],central_v["halfspace_m"]) <= self.config.safety_feasibility_tol_m and max(central_v["impulse_mps"],central_v["fuel_mps"]) <= 1e-10),
            certificate_scope="frozen_affine_dynamics_fixed_normal_convex_red_cooperative_problem",
            returned_controls_are_admm=True, hard_clearance_feasible_set_convex=True,
            distributed_objective=self.objective(distributed), centralized_objective=self.objective(u),
            objective_gap=abs(self.objective(distributed)-self.objective(u)),
            strong_convexity=strong_convexity, dual_lower_bound=lower,
            candidate_minus_lower_bound=raw_gap,
            convex_objective_gap_bound=gap_bound if feasible and raw_gap >= -1e-9 else None,
            optimality_tolerance=self.config.split_admm_certificate_tol,
            feasibility_tolerance_m=self.config.safety_feasibility_tol_m,
            central_kkt_residual=float(np.linalg.norm(stationarity)),
            distributed_stationarity=float(np.linalg.norm(distributed_stationarity)),
            central_safety_violation=max(central_v["separation_m"], central_v["halfspace_m"], central_v["boundary_m"]),
            distributed_safety_violation=max(dist_v["separation_m"], dist_v["halfspace_m"], dist_v["boundary_m"]),
            reference_proves_convex_optimum=bool(feasible and raw_gap >= -1e-9 and gap_bound <= self.config.split_admm_certificate_tol),
            physical_violations_distributed=dist_v, physical_violations_central=central_v)


def physical_violations(game, config, states, controls):
    distance = boundary = impulse = fuel = 0.
    for i, p in enumerate(game.players):
        xs, us = states[p.id][1:], controls[p.id]
        boundary = max(boundary, float(np.max(np.linalg.norm(xs[:, :3], axis=1)-game.max_range)))
        impulse = max(impulse, float(np.max(np.linalg.norm(us, axis=1)-p.max_impulse)))
        fuel = max(fuel, float(np.linalg.norm(us, axis=1).sum()-p.fuel))
        for q in game.players[i+1:]:
            distance = max(distance, game.safety_distance*config.execution_keepout_scale-float(np.min(np.linalg.norm(xs[:, :3]-states[q.id][1:, :3], axis=1))))
        for track in game.fixed_opponent_trajectories.values():
            opponent = np.asarray([track[min(k+1, len(track)-1), :3] for k in range(game.horizon)])
            distance = max(distance, game.opponent_clearance*config.execution_keepout_scale-float(np.min(np.linalg.norm(xs[:, :3]-opponent, axis=1))))
    return dict(separation_m=max(0., distance), boundary_m=max(0., boundary),
                impulse_mps=max(0., impulse), fuel_mps=max(0., fuel))


def solve_soft_slack_state_control(game, config, nominal):
    """Solve the frozen affine state/control problem with true soft slacks.

    One nonnegative variable ``s_j`` is attached to every fixed-normal state
    halfspace: ``a_j X + s_j >= b_j``.  The original tracking/control objective
    is augmented by ``0.5 * slack_penalty * ||s||^2``.  Range balls, impulse
    balls and total fuel remain hard.  This is a centralized validation path;
    it never labels itself distributed ADMM.
    """
    from .relative_admm import RelativeADMMResult

    frozen = FrozenStateControlProblem(game, config, nominal)
    n_u, n_s = len(frozen.gradient0), len(frozen.planes)
    u0 = frozen.project_controls(game.pack_controls(nominal))
    x0 = frozen.offset + frozen.matrix @ u0
    s0 = np.asarray(
        [max(0.0, plane.bound - float(plane.normal @ x0[plane.indices])) for plane in frozen.planes],
        dtype=float,
    )
    z0 = np.r_[u0, s0]
    penalty = float(config.slack_penalty)

    def objective(z):
        u, slack = z[:n_u], z[n_u:]
        return frozen.objective(u) + 0.5 * penalty * float(slack @ slack)

    def jacobian(z):
        u, slack = z[:n_u], z[n_u:]
        return np.r_[frozen.hessian @ u + frozen.gradient0, penalty * slack]

    def inequalities(z):
        u, slack = z[:n_u], z[n_u:]
        x = frozen.offset + frozen.matrix @ u
        values = [
            float(plane.normal @ x[plane.indices]) - plane.bound + slack[j]
            for j, plane in enumerate(frozen.planes)
        ]
        for indices, radius in frozen.balls:
            values.append(radius - float(np.linalg.norm(x[indices])))
        for i, player in enumerate(game.players):
            block = u[i*frozen.width:(i+1)*frozen.width].reshape(frozen.h, 3)
            values.extend(float(player.max_impulse - np.linalg.norm(pulse)) for pulse in block)
            values.append(float(player.fuel - np.sum(np.linalg.norm(block, axis=1))))
        return np.asarray(values, dtype=float)

    bounds = []
    for player in game.players:
        bounds.extend([(-float(player.max_impulse), float(player.max_impulse))] * frozen.width)
    bounds.extend([(0.0, None)] * n_s)
    solved = minimize(
        objective,
        z0,
        jac=jacobian,
        method="SLSQP",
        bounds=bounds,
        constraints={"type": "ineq", "fun": inequalities},
        options={"maxiter": 2000, "ftol": 1.0e-12, "disp": False},
    )
    vector = np.asarray(solved.x, dtype=float)
    u, slack = vector[:n_u], np.maximum(vector[n_u:], 0.0)
    controls = game.unpack_controls(u)
    states = game.rollout_all(controls)
    relaxed_values = inequalities(np.r_[u, slack])
    relaxed_feasible = bool(np.min(relaxed_values, initial=0.0) >= -1.0e-7)
    actual = physical_violations(game, config, states, controls)
    actual_safe = bool(
        max(actual["separation_m"], actual["boundary_m"]) <= config.safety_feasibility_tol_m
        and max(actual["impulse_mps"], actual["fuel_mps"]) <= 1.0e-10
    )
    # KKT multiplier estimate for the relaxed plane constraints.  These are
    # evidence diagnostics, not an input that rewrites the SLSQP solution.
    plane_values = relaxed_values[:n_s]
    active = plane_values <= 1.0e-6
    plane_jac = np.zeros((n_s, n_u + n_s))
    for j, plane in enumerate(frozen.planes):
        plane_jac[j, :n_u] = plane.normal @ frozen.matrix[plane.indices]
        plane_jac[j, n_u + j] = 1.0
    grad = jacobian(np.r_[u, slack])
    multipliers = np.zeros(n_s)
    if np.any(active):
        multipliers[active] = nnls(plane_jac[active].T, grad, maxiter=max(1000, 30*int(active.sum())))[0]
    stationarity = grad - plane_jac.T @ multipliers
    diagnostics = dict(
        solver="soft_state_constraint_slack_slsqp",
        formulation="frozen_affine_cooperative_state_control_with_nonnegative_slack",
        converged=bool(solved.success and relaxed_feasible),
        convergence_reason=str(solved.message),
        constraints_feasible=relaxed_feasible,
        relaxed_constraints_feasible=relaxed_feasible,
        actual_hard_constraints_feasible=actual_safe,
        physical_violations=actual,
        slack_variables=slack.copy(),
        slack_labels=[plane.label for plane in frozen.planes],
        slack_penalty=penalty,
        slack_objective=0.5 * penalty * float(slack @ slack),
        base_objective=frozen.objective(u),
        total_objective=objective(np.r_[u, slack]),
        slack_enters_constraints=True,
        slack_enters_objective=True,
        state_control_coupling="X=offset+M@U; fixed-normal state halfspaces softened by s>=0",
        relaxed_plane_residuals=plane_values,
        estimated_plane_multipliers=multipliers,
        relaxed_stationarity_residual=float(np.linalg.norm(stationarity)),
        centralized_validation_path=True,
        distributed_admm=False,
        covariance_optimized=False,
        joint_feedback=False,
        horizon=game.horizon,
    )
    return RelativeADMMResult(
        {player.id: controls[player.id][0].copy() for player in game.players},
        states,
        controls,
        diagnostics,
    )


def solve_state_control_from_game(game, config, warm_controls=None, *, freeze_duals=False, warm_duals=None):
    """Action-compatible entry, with truthful limits on covariance and feedback."""
    from .relative_admm import RelativeADMMResult
    if config.enable_covariance or config.enable_feedback_gne or config.enable_exact_coupled_gne or config.feedback_gne_validation_mode:
        raise ValueError("state_control mode requires covariance and feedback GNE disabled; these models are not implemented here")
    if not config.enable_slack_variables:
        raise ValueError("state_control mode requires state/control auxiliary variables")
    # This mode always propagates the requested physical model. A CW Jacobian
    # may be selected, but its nominal affine offset is still retained.
    game.optimization_dynamics = game.dynamics_backend
    nominal = {}
    for p in game.players:
        old = (warm_controls or {}).get(p.id)
        nominal[p.id] = np.vstack((old[1:], old[-1:])) if old is not None and len(old) == game.horizon else np.tile(game.rule_actions.get(p.id, np.zeros(3)), (game.horizon, 1))
    nominal = game.clip_sequences(nominal)
    if bool(getattr(config, "enable_soft_constraint_slack", False)):
        return solve_soft_slack_state_control(game, config, nominal)
    outer_history = []
    nonlinear = game.dynamics_backend != "cw" or game.perturbation is not None
    outer_count = max(2, config.iterative_linearization_iters) if nonlinear else 1
    outer_converged = not nonlinear
    for outer in range(outer_count):
        frozen = FrozenStateControlProblem(game, config, nominal)
        u, diagnostics = frozen.solve(game.pack_controls(nominal), freeze_duals=freeze_duals,
            warm_duals=warm_duals,warm_shift=1 if outer==0 else 0)
        warm_duals=diagnostics["warm_start_state_control"]
        controls = game.unpack_controls(u)
        states = game.rollout_all(controls)
        affine = (frozen.offset+frozen.matrix @ u).reshape(len(game.players), frozen.xwidth)
        error = max(float(np.max(np.abs(affine[i]/frozen.dx[i]-states[p.id][1:].reshape(-1)))) for i, p in enumerate(game.players))
        change = float(np.max(np.abs(u-game.pack_controls(nominal))))
        actual = physical_violations(game, config, states, controls)
        actual_ok = max(actual["separation_m"], actual["boundary_m"]) <= config.safety_feasibility_tol_m and max(actual["impulse_mps"], actual["fuel_mps"]) <= 1e-10
        outer_history.append(dict(iteration=outer+1, inner_converged=diagnostics["converged"], linearization_error=error, control_change_mps=change, actual_physical_violations=actual))
        if nonlinear:
            outer_converged = bool(outer >= 1 and diagnostics["converged"] and actual_ok and error <= config.scp_linearization_tol and change <= config.scp_linearization_tol)
        if outer_converged:
            break
        nominal = controls
    try:
        comparison = frozen.centralized_audit(u) if config.enable_centralized_audit else dict(audit_performed=False, status="not_requested", reference_proves_convex_optimum=False)
    except Exception as exc:
        # An optional diagnostic must not replace a valid distributed action.
        comparison = dict(audit_performed=False, status="audit_error", error=f"{type(exc).__name__}: {exc}", reference_proves_convex_optimum=False)
    diagnostics.update(solver="state_control_admm", formulation="cooperative_red_frozen_convex",
        converged=bool(diagnostics["converged"] and outer_converged),
        constraints_feasible=bool(diagnostics["constraints_feasible"] and actual_ok),
        nonlinear_outer_converged=outer_converged, nonlinear_outer_history=outer_history,
        centralized_comparison=comparison, covariance_optimized=False, joint_feedback=False,
        coordination_scope="in_process_edge_projection_scheduler", communicated_edges=[(game.ids[i], game.ids[j]) for i,j in frozen.edge_pairs],
        enable_slack_variables=True, enable_covariance=False, dynamics_model=game.dynamics_backend,
        linearization_error=error, horizon=game.horizon)
    # A frozen convex certificate is not a certificate for nonlinear execution.
    if nonlinear:
        comparison["reference_proves_convex_optimum"] = False
        comparison["execution_scope_exclusion"] = "nonlinear_physical_rollout"
    diagnostics["warm_start_state_control"]["previous_converged"]=diagnostics["converged"]
    return RelativeADMMResult({p.id: controls[p.id][0].copy() for p in game.players}, states, controls, diagnostics)
