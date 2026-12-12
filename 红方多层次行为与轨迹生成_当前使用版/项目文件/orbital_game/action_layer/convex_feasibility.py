"""Verifiable separation certificates for halfspaces and impulse balls.

If A*u>=b and ||u_k||<=cap_k, every nonnegative lambda satisfies
lambda*b <= sum_k cap_k*||(A.T*lambda)_k||. A strict contradiction
certifies infeasibility regardless of how lambda was found. No conclusion is
drawn when the numerical search does not find a separating multiplier.
"""
import numpy as np
from scipy.optimize import minimize


def halfspace_ball_infeasibility(A,b,caps,*,tolerance=1e-6,max_iter=500):
    A,b,caps=np.asarray(A,dtype=float),np.asarray(b,dtype=float),np.asarray(caps,dtype=float)
    if A.shape != (len(b),3*len(caps)) or np.any(caps<0) or not all(np.all(np.isfinite(x)) for x in (A,b,caps)):
        raise ValueError("invalid finite halfspace/ball certificate inputs")
    if not len(b):return dict(certified_infeasible=False,status="no_halfspaces")
    def score(weights):
        blocks=(A.T@weights).reshape(-1,3)
        norms=np.linalg.norm(blocks,axis=1)
        directions=np.divide(blocks,norms[:,None],out=np.zeros_like(blocks),where=norms[:,None]>0)
        gap=float(weights@b-caps@norms)
        grad=b-A@(caps[:,None]*directions).reshape(-1)
        return gap,grad
    result=minimize(lambda x:-score(x)[0],np.full(len(b),1./len(b)),
        jac=lambda x:-score(x)[1],bounds=[(0.,1.)]*len(b),
        constraints={"type":"eq","fun":lambda x:x.sum()-1.,"jac":lambda x:np.ones(len(b))},
        method="SLSQP",options={"maxiter":max_iter,"ftol":1e-12})
    weights=np.maximum(0.,np.nan_to_num(result.x,nan=0.,posinf=0.,neginf=0.))
    if weights.sum()==0:return dict(certified_infeasible=False,status="no_valid_multiplier")
    weights/=weights.sum()
    combined=A.T@weights
    rhs=float(weights@b)
    support=float(caps@np.linalg.norm(combined.reshape(-1,3),axis=1))
    # Deliberately conservative floating-point guard. This is a numerical
    # certificate, not an exact-arithmetic interval proof.
    guard=1e-10*max(1.,abs(rhs),support,float(np.abs(weights)@np.abs(b)))
    margin=rhs-support-guard
    return dict(certified_infeasible=bool(margin>tolerance),weights=weights,
        weighted_required=rhs,maximum_reachable_support=support,roundoff_guard=guard,
        minimum_max_halfspace_violation_m=margin,solver_success=bool(result.success),
        solver_message=str(result.message),iterations=int(result.nit),
        scope="fixed_halfspaces_and_per_step_impulse_balls_only",
        status="separating_multiplier_found" if margin>tolerance else "infeasibility_not_proven")
