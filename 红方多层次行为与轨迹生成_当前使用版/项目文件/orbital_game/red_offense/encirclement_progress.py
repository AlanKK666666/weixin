"""Actual-state ring measurements for contract P44/P47, never reference-only.

The contract's fixed-radius equality alone does not ensure angular coverage.
Plane and angular criteria below are explicit engineering checks, not quoted
contract thresholds or a proof that a 3-D evader cannot escape a planar ring.
"""
import numpy as np

RING_E1=np.array([1.,0.,0.])
RING_E2=np.array([0.,.8,.6])
RING_NORMAL=np.cross(RING_E1,RING_E2)


def select_capture_member(members, target, defenders, approach_speed):
    """Prefer an open predicted approach corridor after a verified blockade.

    Constant relative velocity is a heuristic. It does not presume the hidden
    defender assignment or replace action-layer collision checking.
    """
    candidates=[];details={}
    for member in members:
        direction=np.asarray(target.position)-member.position
        distance=float(np.linalg.norm(direction))
        duration=distance/max(approach_speed,1e-9)
        velocity=target.velocity+direction/max(duration,1e-9)
        clearances=[]
        for defender in defenders:
            if not defender.alive:continue
            r=member.position-defender.position;v=velocity-defender.velocity
            time=float(np.clip(-r@v/max(float(v@v),1e-12),0,duration))
            clearances.append(float(np.linalg.norm(r+v*time)))
        clearance=min(clearances) if clearances else None
        details[member.craft_id]=dict(predicted_corridor_clearance_m=clearance,
            approach_time_s=duration,model="constant_relative_velocity",safety_guarantee=False)
        candidates.append((-(clearance or 0.),distance,(*member.position.tolist(),*member.velocity.tolist(),member.craft_id),member))
    if not candidates:raise ValueError("capture selection needs a live member")
    return min(candidates,key=lambda item:item[:3])[-1],details


def measure_ring(positions, target, radius, *, elapsed_times=None, distance_weight=1., time_weight=.1):
    points=np.asarray(positions,dtype=float).reshape(-1,3)
    target=np.asarray(target,dtype=float).reshape(3)
    if not len(points) or not np.isfinite(radius) or radius<=0 or not np.all(np.isfinite(points)) or not np.all(np.isfinite(target)):
        raise ValueError("ring measurement needs finite members, target and positive radius")
    times=np.zeros(len(points)) if elapsed_times is None else np.asarray(elapsed_times,dtype=float)
    if times.shape!=(len(points),) or not np.all(np.isfinite(times)) or np.any(times<0):
        raise ValueError("one finite nonnegative elapsed time per member required")
    rel=points-target;dist=np.linalg.norm(rel,axis=1)
    angles=np.sort(np.arctan2(rel@RING_E2,rel@RING_E1))
    gaps=np.diff(np.r_[angles,angles[0]+2*np.pi])
    pair=[float(np.linalg.norm(points[i]-points[j])) for i in range(len(points)) for j in range(i)]
    return dict(member_count=len(points),radius_m=float(radius),
        max_radius_error_m=float(np.max(np.abs(dist-radius))),
        max_plane_error_m=float(np.max(np.abs(rel@RING_NORMAL))),
        max_angular_gap_rad=float(np.max(gaps)),min_pair_distance_m=min(pair) if pair else None,
        contract_distance_term=float(distance_weight*np.sum(dist**2)),
        contract_time_term=float(time_weight*np.sum(times)),
        contract_J_capture=float(distance_weight*np.sum(dist**2)+time_weight*np.sum(times)),
        objective_scope="P44 evaluated on actual states/times; not an optimality certificate")
