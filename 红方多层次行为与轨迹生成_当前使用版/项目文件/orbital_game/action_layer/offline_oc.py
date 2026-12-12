"""Opt-in projected ALM/quasi-Newton OC, against fixed rule opponents.

No game equilibrium is inferred. The raw gradient need not vanish on a thrust
ball boundary; stationarity uses its projected natural map instead.
"""
from pathlib import Path
from dataclasses import asdict
import hashlib,json
import numpy as np

def solve_offline_oc(model):
    cfg=model.config;ids=model.ids;horizon=model.horizon
    caps=np.array([min(model.problem.max_impulse,float(model.problem.controlled[c].fuel),
        float(model.problem.intent_parameters.get(c,{}).get('behavior_control_cap_mps',model.problem.max_impulse))) for c in ids])
    fuel=np.array([max(0.,float(model.problem.controlled[c].fuel)-float(
        model.problem.intent_parameters.get(c,{}).get('fuel_reserve_mps',0.))) for c in ids])
    caps=np.minimum(caps,fuel);scale=np.repeat(caps,horizon*3);free=scale>0
    def unpack(x):
        full=np.zeros(len(scale));full[free]=scale[free]*x
        return model._unpack(full)
    def project(x):
        full=np.zeros(len(scale));full[free]=scale[free]*x
        a=full.reshape(len(ids),horizon,3)
        for i in range(len(ids)):
            norms=np.linalg.norm(a[i],axis=1);r=np.minimum(caps[i],norms)
            if r.sum()>fuel[i]:
                lo,hi=0.,float(np.max(norms))
                while hi-lo>np.finfo(float).eps*max(1.,hi)*8:
                    mid=(lo+hi)/2
                    if np.minimum(caps[i],np.maximum(norms-mid,0.)).sum()>fuel[i]:lo=mid
                    else:hi=mid
                r=np.minimum(caps[i],np.maximum(norms-hi,0.))
            a[i]*=np.divide(r,norms,out=np.zeros_like(r),where=norms>0)[:,None]
        return np.divide(a.reshape(-1)[free],scale[free])
    def cost(x):return model._team_cost(unpack(x))
    def constraints(x):return model._constraints(unpack(x),positive_only=False)
    def gradient(fun,x):
        eps=float(cfg.open_loop_fd_eps);g=np.zeros(len(x))
        for i in range(len(x)):
            delta=np.zeros(len(x));delta[i]=eps
            g[i]=(fun(x+delta)-fun(x-delta))/(2*eps)
        return g
    seed=model._seed_vector();x=np.divide(seed[free],scale[free]);x=project(x)
    lam=np.zeros_like(constraints(x));rho=float(cfg.open_loop_rho_init);B=np.eye(len(x))
    iterations=0;outer=0;history=[];reason='no_control_authority';tol=float(cfg.open_loop_newton_tol)
    last_outer_x=None;last_primal=None;stalled_outer=0
    checkpoint=None
    if cfg.open_loop_offline_checkpoint_dir:
        root=Path(__file__).resolve().parents[2];folder=Path(cfg.open_loop_offline_checkpoint_dir).resolve()
        if not folder.is_relative_to(root):raise ValueError('OC checkpoints must stay in project')
        folder.mkdir(parents=True,exist_ok=True)
        def serial(v):
            if isinstance(v,np.ndarray):return v.tolist()
            if isinstance(v,np.generic):return v.item()
            raise TypeError(type(v).__name__)
        identity=json.dumps(asdict(model.problem),default=serial,sort_keys=True)
        checkpoint=folder/(hashlib.sha256(identity.encode()).hexdigest()+'.json')
        if checkpoint.exists():
            previous=json.loads(checkpoint.read_text(encoding='utf-8'))
            x=np.array(previous['x']);lam=np.array(previous['lambda']);rho=previous['rho'];B=np.array(previous['B'])
            iterations=previous['iterations'];outer=previous['outer']
    def persist(status):
        if checkpoint:
            checkpoint.write_text(json.dumps({'x':x.tolist(),'lambda':lam.tolist(),'rho':rho,
                'B':B.tolist(),'iterations':iterations,'outer':outer,'status':status,
                'problem_identity':identity},allow_nan=False),encoding='utf-8')
    initial=cost(x)
    if len(x):
        try:
            while True:
                outer+=1
                def merit(q):
                    g=constraints(q);p=np.maximum(lam+rho*g,0.)
                    return cost(q)+float((p@p-lam@lam)/(2*rho))
                grad=gradient(merit,x)
                while True:
                    natural=x-project(x-grad);res=float(np.max(np.abs(natural),initial=0.))
                    viol=float(np.max(np.maximum(constraints(x),0.),initial=0.));history.append(res)
                    if res<=tol:break
                    try:direction=np.linalg.solve(B+np.eye(len(x))*1e-10,-grad)
                    except np.linalg.LinAlgError:direction=-grad
                    if grad@direction>=0:direction=-grad
                    alpha=1.;accepted=False;old=merit(x)
                    while alpha>np.finfo(float).eps*16:
                        trial=project(x+alpha*direction);step=trial-x
                        if np.linalg.norm(step)<=np.finfo(float).eps*max(1.,np.linalg.norm(x))*32:break
                        if merit(trial)<=old+1e-4*float(grad@step):accepted=True;break
                        alpha*=.5
                    if not accepted:
                        # A projected gradient step supplies a descent fallback.
                        direction=-grad;alpha=1.
                        while alpha>np.finfo(float).eps*16:
                            trial=project(x+alpha*direction);step=trial-x
                            if merit(trial)<=old+1e-4*float(grad@step) and np.linalg.norm(step)>1e-14:
                                accepted=True;break
                            alpha*=.5
                    if not accepted:reason='line_search_stagnation';break
                    new_grad=gradient(merit,trial);y=new_grad-grad;sy=float(step@y);Bs=B@step
                    if sy>1e-12 and float(step@Bs)>1e-12:
                        B=B+np.outer(y,y)/sy-np.outer(Bs,Bs)/float(step@Bs)
                    else:B=np.eye(len(x))
                    x=trial;grad=new_grad;iterations+=1;persist('in_progress')
                g=constraints(x);primal=float(np.max(np.maximum(g,0.),initial=0.))
                new_lam=np.maximum(lam+rho*g,0.)
                # The same gradient map with updated multipliers is independently evaluated.
                def lagrangian(q):return cost(q)+float(new_lam@constraints(q))
                final_grad=gradient(lagrangian,x)
                if not np.all(np.isfinite(final_grad)) or not np.isfinite(primal):
                    stationarity=float(np.finfo(float).max);comp=float(np.finfo(float).max);reason='nonfinite_numerical_failure';break
                stationarity=float(np.max(np.abs(x-project(x-final_grad)),initial=0.))
                comp=float(np.max(np.abs(new_lam*g),initial=0.))
                if stationarity<=tol and primal<=tol and comp<=tol:
                    lam=new_lam;reason='projected_kkt_tol';break
                if reason=='line_search_stagnation':break
                # Multiplier growth cannot repair an unchanged infeasible
                # primal solution. Detect actual stagnation at maximum penalty,
                # rather than adding an arbitrary total iteration budget.
                if rho>=cfg.open_loop_rho_max and last_outer_x is not None and primal>tol:
                    unchanged=np.linalg.norm(x-last_outer_x,ord=np.inf)<=tol*.01
                    no_improvement=primal>=last_primal-tol*.01
                    stalled_outer=stalled_outer+1 if unchanged and no_improvement else 0
                    if stalled_outer>=3:reason='constraint_stagnation';break
                last_outer_x=x.copy();last_primal=primal
                if np.linalg.norm(new_lam-lam)<=np.finfo(float).eps*max(1.,np.linalg.norm(lam))*32 and rho>=cfg.open_loop_rho_max:
                    reason='multiplier_stagnation';break
                lam=new_lam;rho=min(cfg.open_loop_rho_max,rho*cfg.open_loop_rho_scale);B=np.eye(len(x));persist('in_progress')
        except KeyboardInterrupt:
            persist('interrupted_unverified');raise
    else:
        stationarity=0.;primal=float(np.max(np.maximum(constraints(x),0.),initial=0.));comp=0.
        reason='projected_kkt_tol' if primal<=tol else 'zero_authority_infeasible'
    sequences=unpack(x);states=model._predictions(sequences);persist(reason)
    return {c:sequences[c][0].copy() for c in ids},states,sequences,{
        'algorithm':f'projected_alm_quasi_newton_oc_h{horizon}',
        'solution_class':'optimal_control_against_predicted_opponent','has_blue_decision_vars':False,
        'kkt_residual':stationarity,'projected_stationarity':stationarity,'normalized_primal':primal,
        'complementarity_residual':comp,'constraints_feasible':primal<=tol,
        'converged':reason=='projected_kkt_tol','convergence_reason':reason,
        'iteration_count':iterations,'alm_iterations':outer,'newton_iterations':iterations,
        'horizon':horizon,'tolerance':tol,'cost_decrease':initial-cost(x),
        'kkt_residual_history':history,'offline_iteration_limit':None,'checkpoint':str(checkpoint) if checkpoint else None,
        'raw_gradient_inf':float(np.max(np.abs(final_grad),initial=0.)) if len(x) else 0.,
        'optimality_certificate_applies_to_executed':False,'scope':'local constrained OC; independent reference and execution audit required'}
