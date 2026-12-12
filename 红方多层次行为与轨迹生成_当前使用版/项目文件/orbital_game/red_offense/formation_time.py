"""Finite-grid common arrival planning for a fixed 3-D ring (contract P44/P47).

Each candidate is a convex minimum-energy transfer with exact terminal state,
Euclidean impulse balls and total fuel. Time is the outer objective; effort is
only a tie breaker. Shorter candidates need independently checked separating
multipliers before a finite-grid time optimum may be claimed. Target forecasts,
fixed slots, piecewise-constant controls and CW are explicit model restrictions.
"""
import numpy as np
from scipy.optimize import minimize
from ..core.dynamics import CWDynamics
from ..action_layer.convex_feasibility import halfspace_ball_infeasibility


def _transfer(F,delta,cap,fuel,*,halfspaces=None,initial_controls=None):
    h=F.shape[1]//3
    scale=np.maximum(np.sum(np.linalg.norm(F.reshape(6,h,3),axis=2),axis=1)*cap,1e-6)
    E=F*cap/scale[:,None];rhs=delta/scale
    # A certificate for a relaxation without fuel remains sufficient for
    # infeasibility with fuel; failure to find one is never called infeasible.
    certificate=halfspace_ball_infeasibility(np.r_[E,-E],np.r_[rhs,-rhs],np.ones(h),tolerance=1e-7)
    certificate["normalized_support_gap"]=certificate.pop("minimum_max_halfspace_violation_m",None)
    certificate["units"]="row-normalized terminal equalities, not metres"
    certificate["terminal_row_scales"]=scale
    if certificate["certified_infeasible"]:
        return None,dict(status="terminal_impulse_certificate",certificate=certificate)
    initial=np.linalg.lstsq(E,rhs,rcond=None)[0].reshape(h,3)
    initial/=np.maximum(1.,np.linalg.norm(initial,axis=1))[:,None]
    if initial_controls is not None:initial=np.asarray(initial_controls)/cap
    def balls(x):return 1.-np.sum(x.reshape(h,3)**2,axis=1)
    def ball_jac(x):
        jac=np.zeros((h,3*h))
        for k in range(h):jac[k,3*k:3*k+3]=-2*x[3*k:3*k+3]
        return jac
    def fuel_jac(x):
        q=x.reshape(h,3);norm=np.linalg.norm(q,axis=1)
        return (-cap*np.divide(q,norm[:,None],out=np.zeros_like(q),where=norm[:,None]>1e-15)).ravel()
    constraints=[dict(type="eq",fun=lambda x:E@x-rhs,jac=lambda x:E),
                 dict(type="ineq",fun=balls,jac=ball_jac)]
    if fuel<h*cap:
        constraints.append(dict(type="ineq",fun=lambda x:fuel-cap*np.linalg.norm(x.reshape(h,3),axis=1).sum(),jac=fuel_jac))
    if halfspaces is not None:
        G,b=halfspaces
        constraints.append(dict(type="ineq",fun=lambda x:G@(cap*x)-b,jac=lambda x:cap*G))
    solved=minimize(lambda x:.5*float(x@x),initial.ravel(),jac=lambda x:x,
        constraints=constraints,method="SLSQP",options=dict(maxiter=300,ftol=1e-11))
    controls=cap*solved.x.reshape(h,3)
    error=F@controls.ravel()-delta
    valid=(np.max(np.abs(error[:3]))<=1e-4 and np.max(np.abs(error[3:]))<=1e-7
        and np.max(np.linalg.norm(controls,axis=1))<=cap+1e-9
        and np.sum(np.linalg.norm(controls,axis=1))<=fuel+1e-9
        and (halfspaces is None or np.min(G@controls.ravel()-b)>=-1e-6))
    return (controls if valid else None),dict(status="feasible_transfer" if valid else "solver_unresolved",
        solver_success=bool(solved.success),message=str(solved.message),iterations=int(solved.nit),
        terminal_position_error_m=float(np.max(np.abs(error[:3]))),
        terminal_velocity_error_mps=float(np.max(np.abs(error[3:]))),
        impulse_excess_mps=float(max(0.,np.max(np.linalg.norm(controls,axis=1))-cap)),
        fuel_used_mps=float(np.sum(np.linalg.norm(controls,axis=1))),
        frozen_safety_halfspaces=0 if halfspaces is None else len(b))


def _avoid_defenders(A,B,x0,controls,F,delta,cap,fuel,dt,block_steps,opponents,clearance):
    """Solve convex inner approximations of sampled exterior-ball constraints.

    Deterministic bent guides select local corridors. A failed corridor does not
    prove infeasibility of the nonlinear problem. Every accepted halfspace lies
    wholly outside its ball, but this says nothing about inter-sample clearance.
    """
    count=len(controls);h=count//block_steps
    free=[np.asarray(x0)];maps=[np.zeros((6,3*h))]
    for k in range(count):
        free.append(A@free[-1]);M=A@maps[-1]
        M[:,3*(k//block_steps):3*(k//block_steps)+3]+=B/block_steps
        maps.append(M)
    free=np.asarray(free);maps=np.asarray(maps)
    initial=controls.reshape(h,block_steps,3).sum(axis=1)
    nominal=free[:,:3]+np.einsum('kij,j->ki',maps[:,:3],initial.ravel())
    clock=np.arange(count+1)*dt
    predicted=[np.asarray(o)[:3]+clock[:,None]*np.asarray(o)[3:] for o in opponents.values()]
    if min(np.min(np.linalg.norm(nominal-p,axis=1)) for p in predicted)>=clearance-1e-6:
        return controls,dict(required=False,attempts=[])
    # An unsafe fixed endpoint cannot be repaired by bending the interior path.
    if any(np.min(np.linalg.norm((nominal-p)[[0,-1]],axis=1))<clearance-1e-6 for p in predicted):
        return None,dict(required=True,attempts=[],reason="fixed_endpoint_inside_forecast_clearance")
    direction=nominal[-1]-nominal[0]
    direction=direction/max(np.linalg.norm(direction),1e-12)
    basis=np.eye(3)[int(np.argmin(np.abs(direction)))]
    side=basis-direction*np.dot(basis,direction);side/=max(np.linalg.norm(side),1e-12)
    attempts=[]
    for bend in (0.,2.,-2.):
        guide=nominal+bend*clearance*np.sin(np.linspace(0,np.pi,count+1))[:,None]*side
        rows=[];bounds=[]
        for p in predicted:
            delta_guide=guide-p;norm=np.linalg.norm(delta_guide,axis=1)
            normals=np.divide(delta_guide,norm[:,None],out=np.tile(side,(count+1,1)),where=norm[:,None]>1e-10)
            rows.extend(np.einsum('ki,kij->kj',normals[1:],maps[1:,:3]))
            bounds.extend(clearance-np.sum(normals[1:]*(free[1:,:3]-p[1:]),axis=1))
        u,diag=_transfer(F,delta,cap,fuel,halfspaces=(np.asarray(rows),np.asarray(bounds)),initial_controls=initial)
        attempts.append(dict(guide_bend_scale=bend,**diag))
        if u is not None:
            return np.repeat(u/block_steps,block_steps,axis=0),dict(required=True,attempts=attempts,
                scope="local frozen-normal sampled safety; no nonlinear global optimum")
    return None,dict(required=True,attempts=attempts,reason="all_declared_corridors_unresolved")


def plan_ring_transfer(states, fuels, target_state, offsets, *, mean_motion, dt,
                       max_impulse, candidate_times, control_block_steps=3,
                       safety_distance=0., opponents=None, opponent_clearance=0.,max_range=np.inf,
                       distance_weight=1.,time_weight=.1,integration_step_s=1.,target_forecast=None):
    ids=tuple(states)
    if not ids or set(ids)!=set(offsets) or set(ids)!=set(fuels):raise ValueError("member sets must match")
    times=sorted(set(float(t) for t in candidate_times));block_dt=dt*control_block_steps
    if dt<=0 or max_impulse<=0 or control_block_steps<1 or int(control_block_steps)!=control_block_steps or not times:
        raise ValueError("positive time/control settings required")
    control_block_steps=int(control_block_steps)
    if any(not np.isfinite(t) or t<2*block_dt or abs(t/block_dt-round(t/block_dt))>1e-8 for t in times):
        raise ValueError("each candidate needs at least two whole control blocks")
    if time_weight<=0 or distance_weight<0:raise ValueError("positive time and nonnegative distance weights required")
    target=np.asarray(target_state,dtype=float).reshape(6)
    count=int(round(times[-1]/dt))
    if target_forecast is None:
        target_samples=np.tile(target,(count+1,1))
        target_samples[:,:3]+=np.arange(count+1)[:,None]*dt*target[3:]
    else:
        target_samples=np.asarray(target_forecast,dtype=float)
        if target_samples.ndim!=2 or target_samples.shape[1]!=6 or len(target_samples)<count+1 or not np.all(np.isfinite(target_samples)):
            raise ValueError("target forecast must contain finite six-state samples for every candidate")
        if not np.allclose(target_samples[0],target,rtol=0,atol=1e-8):raise ValueError("target forecast must start at current observation")
    radius=np.array([np.linalg.norm(offsets[cid]) for cid in ids])
    if np.max(np.abs(radius-radius[0]))>1e-8:raise ValueError("fixed ring offsets must have one common radius")
    if integration_step_s<=0 or not np.isfinite(integration_step_s):raise ValueError("positive integration step required")
    A,Bacc=CWDynamics(mean_motion).discrete_matrices(dt,min(dt,integration_step_s))
    B=Bacc/dt;Ab=np.linalg.matrix_power(A,control_block_steps)
    Bb=sum((np.linalg.matrix_power(A,j)@B for j in range(control_block_steps)),start=np.zeros_like(B))/control_block_steps
    cap=max_impulse*control_block_steps;rows=[];all_shorter_certified=True
    for duration in times:
        h=int(round(duration/block_dt));Phi=np.linalg.matrix_power(Ab,h)
        F=np.hstack([np.linalg.matrix_power(Ab,h-1-k)@Bb for k in range(h)])
        controls={};transfers={};infeasible=False
        for cid in ids:
            arrival=target_samples[h*control_block_steps]
            goal=arrival+np.r_[np.asarray(offsets[cid]),np.zeros(3)]
            u,diag=_transfer(F,goal-Phi@np.asarray(states[cid]),cap,fuels[cid])
            transfers[cid]=diag
            if diag["status"]=="terminal_impulse_certificate":infeasible=True
            if u is not None:controls[cid]=np.repeat(u/control_block_steps,control_block_steps,axis=0)
        if len(controls)==len(ids) and opponents and opponent_clearance>0:
            for cid in ids:
                goal=arrival+np.r_[np.asarray(offsets[cid]),np.zeros(3)]
                adjusted,avoidance=_avoid_defenders(A,B,np.asarray(states[cid]),controls[cid],F,
                    goal-Phi@np.asarray(states[cid]),cap,fuels[cid],dt,control_block_steps,opponents,opponent_clearance)
                transfers[cid]["defender_avoidance"]=avoidance
                if adjusted is None:controls.pop(cid)
                else:
                    controls[cid]=adjusted
                    if avoidance["required"]:
                        # Report the accepted constrained transfer, not stale
                        # effort/residuals from the discarded straight plan.
                        old={k:v for k,v in transfers[cid].items() if k!="defender_avoidance"}
                        transfers[cid].update({k:v for k,v in avoidance["attempts"][-1].items() if k!="guide_bend_scale"})
                        transfers[cid]["unconstrained_transfer"]=old
        trajectories={}
        if len(controls)==len(ids):
            for cid in ids:
                trajectory=[np.asarray(states[cid]).copy()]
                for u in controls[cid]:trajectory.append(A@trajectory[-1]+B@u)
                trajectories[cid]=np.asarray(trajectory)
        min_distance=np.inf;min_opponent=np.inf;largest_range=0.
        if trajectories:
            for i,cid in enumerate(ids):
                largest_range=max(largest_range,float(np.max(np.linalg.norm(trajectories[cid][:,:3],axis=1))))
                for other in ids[:i]:
                    min_distance=min(min_distance,float(np.min(np.linalg.norm(trajectories[cid][:,:3]-trajectories[other][:,:3],axis=1))))
                for opponent in (opponents or {}).values():
                    clock=np.arange(len(trajectories[cid]))*dt
                    predicted=np.asarray(opponent)[:3]+clock[:,None]*np.asarray(opponent)[3:]
                    min_opponent=min(min_opponent,float(np.min(np.linalg.norm(trajectories[cid][:,:3]-predicted,axis=1))))
        safe=bool(trajectories and min_distance>=safety_distance-1e-6 and min_opponent>=opponent_clearance-1e-6 and largest_range<=max_range+1e-6)
        row=dict(duration_s=duration,transfers=transfers,terminal_infeasible_certified=infeasible,
            trajectory_accepted=safe,sampled_min_red_distance_m=None if np.isinf(min_distance) else min_distance,
            sampled_min_opponent_distance_m=None if np.isinf(min_opponent) else min_opponent)
        rows.append(row)
        if safe:
            return dict(found=True,duration_s=duration,states=trajectories,controls=controls,candidates=rows,
                fixed_model_grid_time_optimum_certified=all_shorter_certified,
                contract_J_capture=float(distance_weight*np.sum(radius**2)+time_weight*len(ids)*duration),
                objective_time_origin="remaining maneuver from planning epoch; prior common elapsed time adds a constant",
                sample_dt_s=dt,control_block_steps=control_block_steps,integration_step_s=integration_step_s,
                target_states=target_samples[:h*control_block_steps+1].copy(),
                model="CW supplied target forecast, fixed ring slots, common arrival, bounded ZOH control blocks" if target_forecast is not None else "CW constant-velocity target, fixed ring slots, common arrival, bounded ZOH control blocks",
                execution_time_optimum_certified=False)
        all_shorter_certified &= infeasible
    return dict(found=False,duration_s=None,candidates=rows,fixed_model_grid_time_optimum_certified=False,
                execution_time_optimum_certified=False,reason="no_valid_plan_in_declared_grid; unresolved is not infeasible")
