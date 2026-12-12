"""CW first-command safety repair with a fixed remaining control sequence.

This is a centralized last-line feasibility projection, not an ADMM iteration
or a Nash/optimality certificate. Frozen outward halfspaces cover every sampled
red/red and red/defender constraint at its matching time. Independent rollout
in the caller remains mandatory before accepting any command.
"""
import numpy as np
from scipy.optimize import minimize


def project_first_command(problem,actions,planned_controls,caps,*,keepout,lookahead,tolerance):
    ids=sorted(actions);count=len(ids);width=3*count
    if not ids:return None,dict(status="no_controls")
    sequences={};radii=[];bases={};maps={}
    for index,cid in enumerate(ids):
        sequence=np.asarray((planned_controls or {}).get(cid,np.zeros((lookahead,3))),dtype=float).reshape(-1,3).copy()
        if not len(sequence):sequence=np.zeros((1,3))
        sequences[cid]=sequence
        if len(sequence)>1 and np.max(np.linalg.norm(sequence[1:],axis=1))>caps[cid]+1e-9:
            return None,dict(status="fixed_tail_exceeds_impulse",craft_id=cid)
        reserve=float(problem.intent_parameters.get(cid,{}).get("fuel_reserve_mps",0.))
        available=float(problem.controlled[cid].fuel)-reserve-float(np.linalg.norm(sequence[1:],axis=1).sum())
        if available < -1e-9:return None,dict(status="fixed_tail_exceeds_fuel",craft_id=cid)
        radii.append(min(caps[cid],max(0.,available)))
    scale=np.repeat(radii,3);incoming=np.concatenate([actions[c] for c in ids])
    initial=np.divide(incoming,scale,out=np.zeros_like(incoming),where=scale>0)
    for i in range(count):initial[3*i:3*i+3]/=max(1.,np.linalg.norm(initial[3*i:3*i+3]))
    for index,cid in enumerate(ids):
        A=np.asarray(problem.linear_models[cid]["A"]);B=np.asarray(problem.linear_models[cid]["B"])
        free=[np.asarray(problem.controlled[cid].state)];M=np.zeros((6,width));jac=[M.copy()]
        for k,control in enumerate(sequences[cid]):
            free.append(A@free[-1]+(0 if k==0 else B@control));M=A@M
            if k==0:M[:,3*index:3*index+3]+=B*radii[index]
            jac.append(M.copy())
        bases[cid]=np.asarray(free);maps[cid]=np.asarray(jac)
    lengths={len(x) for x in bases.values()}
    if len(lengths)!=1:return None,dict(status="unequal_fixed_tail_horizons")
    horizon=lengths.pop()-1
    if any(len(o)<=horizon for o in problem.opponent_trajectories.values()):
        return None,dict(status="missing_opponent_prediction")
    attempts=[];candidate=initial.copy()
    for iteration in range(3):
        rows=[];bounds=[]
        nominal={c:bases[c]+np.einsum('kij,j->ki',maps[c],candidate) for c in ids}
        def halfspace(offset,jac,normal_point,distance):
            norm=np.linalg.norm(normal_point)
            normal=normal_point/norm if norm>1e-10 else np.array([1.,0,0])
            rows.append(normal@jac);bounds.append(distance-normal@offset)
        for i,cid in enumerate(ids):
            for k in range(1,horizon+1):
                for other in ids[:i]:
                    halfspace(bases[cid][k,:3]-bases[other][k,:3],maps[cid][k,:3]-maps[other][k,:3],
                        nominal[cid][k,:3]-nominal[other][k,:3],keepout)
                for oid,trajectory in problem.opponent_trajectories.items():
                    halfspace(bases[cid][k,:3]-trajectory[k],maps[cid][k,:3],
                        nominal[cid][k,:3]-trajectory[k],problem.opponent_clearances.get(oid,problem.opponent_clearance))
        G=np.asarray(rows).reshape(-1,width);b=np.asarray(bounds)
        constraints=[]
        if len(b):constraints.append(dict(type="ineq",fun=lambda x:G@x-b,jac=lambda x:G))
        def balls(x):return 1.-np.sum(x.reshape(count,3)**2,axis=1)
        def ball_jac(x):
            jac=np.zeros((count,width))
            for i in range(count):jac[i,3*i:3*i+3]=-2*x[3*i:3*i+3]
            return jac
        constraints.append(dict(type="ineq",fun=balls,jac=ball_jac))
        if np.isfinite(problem.max_range):
            P=np.concatenate([maps[c][1:,:3] for c in ids]);p=np.concatenate([bases[c][1:,:3] for c in ids])
            radius=float(problem.max_range)
            def boundary(x):return (radius**2-np.sum((p+np.einsum('kij,j->ki',P,x))**2,axis=1))/max(radius,1.)
            def boundary_jac(x):return -2*np.einsum('ki,kij->kj',p+np.einsum('kij,j->ki',P,x),P)/max(radius,1.)
            constraints.append(dict(type="ineq",fun=boundary,jac=boundary_jac))
        normalizer=max(float(np.max(scale))**2,1e-12)
        solved=minimize(lambda x:.5*np.sum((scale*x-incoming)**2)/normalizer,candidate,
            jac=lambda x:scale*(scale*x-incoming)/normalizer,constraints=constraints,method="SLSQP",
            options=dict(maxiter=120,ftol=1e-12))
        candidate=solved.x
        affine_margin=float(np.min(G@candidate-b)) if len(b) else float("inf")
        physical={c:bases[c]+np.einsum('kij,j->ki',maps[c],candidate) for c in ids}
        range_violation=max(0.,max(float(np.max(np.linalg.norm(x[1:,:3],axis=1)))-problem.max_range for x in physical.values()))
        cap_excess=max(0.,max(np.linalg.norm((scale*candidate).reshape(count,3),axis=1)-radii))
        valid=bool(np.all(np.isfinite(candidate)) and affine_margin>=-tolerance and range_violation<=tolerance and cap_excess<=1e-10)
        attempts.append(dict(solver_success=bool(solved.success),iterations=int(solved.nit),message=str(solved.message),
            halfspace_margin_m=None if not len(b) else affine_margin,range_violation_m=range_violation,impulse_excess_mps=float(cap_excess)))
        if valid:
            return {cid:(scale*candidate)[3*i:3*i+3].copy() for i,cid in enumerate(ids)},dict(
                status="candidate_feasible",attempts=attempts,horizon=horizon,halfspaces=len(b),
                scope="CW first-command projection, fixed tail; caller must check actual rollout; no optimality certificate")
    return None,dict(status="repair_unresolved",attempts=attempts,scope="not a proof of physical infeasibility")
