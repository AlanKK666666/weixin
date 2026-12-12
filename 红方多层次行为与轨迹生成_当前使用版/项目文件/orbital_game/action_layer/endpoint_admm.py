"""ADMM state copies in constraint directions, with independent edge projections.

Each edge carries one signed normal component per endpoint. Unlike a full
position copy this introduces no artificial tangential consensus penalty.
All primal updates remain local to one craft; only each edge's two scalar
copies are projected together. Fixed-obstacle and range projections are local.
"""
import numpy as np
from scipy.linalg import cho_factor,cho_solve


def solve_endpoint_copies(model,initial,*,freeze_duals=False,warm_duals=None,warm_shift=1):
    cfg,game=model.config,model.game
    count=len(game.players)
    rows=[]; owners=[]; labels=[]; groups=[]
    for plane in model.planes:
        indices=[]
        for owner in np.unique(plane.indices//model.xwidth):
            selected=(plane.indices//model.xwidth)==owner
            row=np.zeros(len(model.offset));row[plane.indices[selected]]=plane.normal[selected]
            indices.append(len(rows));rows.append(row);owners.append(int(owner))
            labels.append(dict(constraint=plane.label,owner=game.ids[owner],kind="signed_normal_component"))
        groups.append(("halfspace",np.array(indices),plane.bound))
    for ix,radius in model.balls:
        indices=[]
        for coordinate in ix:
            row=np.zeros(len(model.offset));row[coordinate]=1.
            indices.append(len(rows));rows.append(row);owners.append(int(coordinate//model.xwidth))
            labels.append(dict(constraint="range:"+str(ix[0]),owner=game.ids[owners[-1]],kind="position_component"))
        groups.append(("ball",np.array(indices),radius))
    R=np.asarray(rows).reshape(len(rows),len(model.offset))
    K=R@model.matrix;b=R@model.offset
    local_rows=[np.flatnonzero(np.asarray(owners)==i) for i in range(count)]
    local_K=[K[ix,i*model.width:(i+1)*model.width] for i,ix in enumerate(local_rows)]
    def project(x):
        z=x.copy()
        for kind,ix,bound in groups:
            if kind=="halfspace":z[ix]+=max(0.,bound-float(z[ix].sum()))/len(ix)
            else:z[ix]*=min(1.,bound/max(float(np.linalg.norm(z[ix])),1e-300))
        return z
    u=model.project_controls(initial);z=project(b+K@u);w=model.du_vector*u
    y=np.zeros(len(z));g=np.zeros(len(u));rho=cfg.split_admm_rho
    warm_ids=[]
    physical_maps=[R[ix,i*model.xwidth:(i+1)*model.xwidth]*model.dx[i][None,:] for i,ix in enumerate(local_rows)]
    if cfg.split_warm_duals and warm_duals and warm_duals.get("horizon")==model.h and warm_duals.get("dt")==game.dt:
        prior=float(warm_duals.get("rho",rho))
        if np.isfinite(prior) and 1e-4<=prior<=1e4:
            rho=prior
            for i,p in enumerate(game.players):
                sy=np.asarray(warm_duals.get("state_multipliers",{}).get(p.id,[]),dtype=float)
                sg=np.asarray(warm_duals.get("control_multipliers",{}).get(p.id,[]),dtype=float)
                if sy.shape!=(model.h,6) or sg.shape!=(model.h,3) or not np.all(np.isfinite(sy)) or not np.all(np.isfinite(sg)):continue
                if warm_shift:sy=np.vstack((sy[1:],sy[-1:]));sg=np.vstack((sg[1:],sg[-1:]))
                if len(local_rows[i]):y[local_rows[i]]=np.linalg.lstsq(rho*physical_maps[i].T,sy.reshape(-1),rcond=1e-8)[0]
                g[i*model.width:(i+1)*model.width]=sg.reshape(-1)/(rho*model.du[i])
                warm_ids.append(p.id)
    if not warm_ids:rho=cfg.split_admm_rho
    history=[];factors=None;converged=False
    for iteration in range(1 if model.infeasibility_bounds else cfg.split_admm_max_iter):
        if factors is None:
            factors=[]
            for i,(m,s,d) in enumerate(zip(model.M,local_K,model.du)):
                su=slice(i*model.width,(i+1)*model.width)
                factors.append(cho_factor(m.T@m+rho*s.T@s+(1+rho)*d*d*np.eye(model.width)+np.diag(model.seed_weights[su])))
        for i,(m,s,d,ix) in enumerate(zip(model.M,local_K,model.du,local_rows)):
            su=slice(i*model.width,(i+1)*model.width)
            rhs=(m.T@(model.ref[i]-model.b[i])+rho*s.T@(z[ix]-y[ix]-b[ix])+rho*d*(w[su]-g[su])
                +model.seed_weights[su]*model.seed_vector[su])
            u[su]=cho_solve(factors[i],rhs)
        x=b+K@u;old_z=z.copy();old_w=w.copy();alpha=cfg.split_over_relaxation
        x_hat=alpha*x+(1-alpha)*old_z;u_hat=alpha*model.du_vector*u+(1-alpha)*old_w
        z=project(x_hat+y);w=model.du_vector*model.project_controls((u_hat+g)/model.du_vector)
        rx=x-z;ru=model.du_vector*u-w
        if not freeze_duals:y+=x_hat-z;g+=u_hat-w
        primal=float(np.linalg.norm(np.r_[rx,ru]));dual=float(rho*np.linalg.norm(K.T@(z-old_z)+model.du_vector*(w-old_w)))
        executed=w/model.du_vector;feasible=model.feasibility(executed)
        distance=max(feasible["separation_m"],feasible["boundary_m"],feasible["halfspace_m"])
        physical_ok=distance<=cfg.safety_feasibility_tol_m and max(feasible["impulse_mps"],feasible["fuel_mps"])<=1e-10
        audit_precision=distance<=min(cfg.safety_feasibility_tol_m,1e-9)
        if iteration<5 or (iteration+1)%25==0:
            history.append(dict(iteration=iteration+1,primal=primal,dual=dual,state_residual=float(np.linalg.norm(rx)),control_residual=float(np.linalg.norm(ru)),
                state_dual_norm=float(np.linalg.norm(y)),control_dual_norm=float(np.linalg.norm(g)),rho=rho,physical=feasible,projection_iterations=1))
        converged=bool(max(primal,dual)<=cfg.split_admm_tol and physical_ok and not model.infeasibility_bounds)
        if converged and (not cfg.enable_centralized_audit or audit_precision):break
        if (iteration+1)%25==0 and cfg.relative_admm_adaptive_rho:
            balance=cfg.split_residual_balance
            new=float(np.clip(rho*(2 if primal>balance*dual else .5 if dual>balance*primal else 1),1e-4,1e4))
            if new!=rho:y*=rho/new;g*=rho/new;rho=new;factors=None
    payload=dict(horizon=model.h,dt=game.dt,rho=rho,previous_converged=converged,
        state_multipliers={p.id:(rho*physical_maps[i].T@y[ix]).reshape(model.h,6) for i,(p,ix) in enumerate(zip(game.players,local_rows))},
        control_multipliers={p.id:(rho*g[i*model.width:(i+1)*model.width]*model.du[i]).reshape(model.h,3) for i,p in enumerate(game.players)})
    return executed,dict(converged=converged,constraints_feasible=physical_ok,iterations=iteration+1,
        primal_residual=primal,dual_residual=dual,state_split_residual=float(np.linalg.norm(rx)),control_split_residual=float(np.linalg.norm(ru)),
        state_dual_norm=float(np.linalg.norm(y)),control_dual_norm=float(np.linalg.norm(g)),
        scaled_state_dual=y.copy(),scaled_control_dual=g.copy(),final_rho=rho,
        state_projection_converged=True,projection_failures=0,audit_precision_reached=audit_precision,
        physical_violations=feasible,residual_history=history,infeasibility_bounds=model.infeasibility_bounds,redundancy_bounds=model.redundancy_bounds,
        state_control_formulation_version=6,state_copy_layout=labels,state_copy_projection="constraint_endpoints",
        state_auxiliary_scaled=z.copy(),state_auxiliary_kind="constraint_components_not_full_states",
        control_auxiliary=executed.reshape(count,model.h,3),primal_control=u.reshape(count,model.h,3).copy(),
        projected_state_coordinates=len(z),eliminated_unconstrained_velocity_copies=True,
        over_relaxation=alpha,residual_balance=cfg.split_residual_balance,
        warm_start_ids=warm_ids,warm_start_previous_converged=warm_duals.get("previous_converged") if warm_duals else None,warm_start_state_control=payload)
