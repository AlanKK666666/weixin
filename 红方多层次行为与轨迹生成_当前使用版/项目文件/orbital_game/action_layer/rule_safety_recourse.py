"""Optional CW multi-burn safety recourse after first-command repair fails.

Future burns establish local feasibility, and are replanned on the next observed
state. This is a centralized safety projection, not a game solver or proof
that a hostile rule defender can always be avoided.
"""
import numpy as np
from scipy.optimize import minimize

def project_sequence(problem,actions,*,horizon,keepout,tolerance):
    ids=sorted(actions);n=len(ids);width=n*horizon*3
    caps=np.array([max(0.,min(problem.max_impulse,problem.controlled[c].fuel,
        float(problem.intent_parameters.get(c,{}).get('behavior_control_cap_mps',problem.max_impulse)))) for c in ids])
    fuels=np.array([max(0.,problem.controlled[c].fuel-float(
        problem.intent_parameters.get(c,{}).get('fuel_reserve_mps',0.))) for c in ids])
    caps=np.minimum(caps,fuels)
    if not np.any(caps):return None,{'status':'zero_control_authority','infeasibility_proven':False}
    if any(len(o)<=horizon for o in problem.opponent_trajectories.values()):
        return None,{'status':'missing_opponent_prediction'}
    scale=np.repeat(caps,horizon*3);target=np.zeros((n,horizon,3))
    for i,c in enumerate(ids):target[i,0]=actions[c]
    target=target.reshape(-1);candidate=np.divide(target,scale,out=np.zeros(width),where=scale>0)
    bases={};maps={}
    for i,c in enumerate(ids):
        A=np.asarray(problem.linear_models[c]['A']);B=np.asarray(problem.linear_models[c]['B'])
        base=[np.array(problem.controlled[c].state)];M=np.zeros((6,width));jac=[M.copy()]
        for k in range(horizon):
            base.append(A@base[-1]);M=A@M;offset=3*(i*horizon+k)
            M[:,offset:offset+3]+=B*caps[i];jac.append(M.copy())
        bases[c]=np.array(base);maps[c]=np.array(jac)
    attempts=[]
    for _ in range(3):
        nominal={c:bases[c]+np.einsum('kij,j->ki',maps[c],candidate) for c in ids}
        rows=[];bounds=[]
        def add(offset,jac,point,distance):
            length=np.linalg.norm(point);normal=point/length if length>1e-10 else np.array([1.,0.,0.])
            rows.append(normal@jac);bounds.append(distance-normal@offset)
        for i,c in enumerate(ids):
            for k in range(1,horizon+1):
                for o in ids[:i]:add(bases[c][k,:3]-bases[o][k,:3],maps[c][k,:3]-maps[o][k,:3],nominal[c][k,:3]-nominal[o][k,:3],keepout)
                for oid,o in problem.opponent_trajectories.items():add(bases[c][k,:3]-o[k],maps[c][k,:3],nominal[c][k,:3]-o[k],problem.opponent_clearances.get(oid,problem.opponent_clearance))
        G=np.array(rows).reshape(-1,width);b=np.array(bounds)
        def pulses(x):return (x*scale).reshape(n,horizon,3)
        def balls(x):return 1.-np.sum(x.reshape(n*horizon,3)**2,axis=1)
        def fuel(x):return fuels-np.linalg.norm(pulses(x),axis=2).sum(axis=1)
        cons=[{'type':'ineq','fun':balls},{'type':'ineq','fun':fuel}]
        if len(b):cons.append({'type':'ineq','fun':lambda x:G@x-b,'jac':lambda x:G})
        if np.isfinite(problem.max_range):
            def ranges(x):
                return np.concatenate([problem.max_range-np.linalg.norm((bases[c]+np.einsum('kij,j->ki',maps[c],x))[1:,:3],axis=1) for c in ids])
            cons.append({'type':'ineq','fun':ranges})
        unit=max(float(np.max(caps))**2,1e-12)
        r=minimize(lambda x:.5*float(np.sum((scale*x-target)**2))/unit,candidate,
            jac=lambda x:scale*(scale*x-target)/unit,method='SLSQP',constraints=cons,options={'ftol':1e-12,'maxiter':200})
        candidate=r.x;seq=pulses(candidate)
        states={c:bases[c]+np.einsum('kij,j->ki',maps[c],candidate) for c in ids};margins=[]
        for i,c in enumerate(ids):
            for k in range(1,horizon+1):
                margins.extend(np.linalg.norm(states[c][k,:3]-states[o][k,:3])-keepout for o in ids[:i])
                margins.extend(np.linalg.norm(states[c][k,:3]-o[k])-problem.opponent_clearances.get(oid,problem.opponent_clearance) for oid,o in problem.opponent_trajectories.items())
                margins.append(problem.max_range-np.linalg.norm(states[c][k,:3]))
        margin=min(margins,default=float('inf'));excess=max(0.,float(np.max(np.linalg.norm(seq,axis=2)-caps[:,None])))
        fuel_excess=max(0.,float(np.max(np.linalg.norm(seq,axis=2).sum(axis=1)-fuels)))
        attempts.append({'message':str(r.message),'iterations':int(r.nit),'minimum_margin_m':float(margin),
            'impulse_excess_mps':excess,'fuel_excess_mps':fuel_excess})
        if np.all(np.isfinite(candidate)) and margin>=-tolerance and excess<=1e-9 and fuel_excess<=1e-9:
            return {c:seq[i] for i,c in enumerate(ids)},{'status':'local_sequence_feasible','attempts':attempts,
                'horizon':horizon,'future_burns':'replanned from actual state; no future execution certificate'}
    return None,{'status':'sequence_repair_unresolved','attempts':attempts,'infeasibility_proven':False}
