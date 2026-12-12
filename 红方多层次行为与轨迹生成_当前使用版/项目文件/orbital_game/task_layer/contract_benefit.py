"""Literal benefit equations in contract paragraphs 19, 21, 23 (image4/10/14).

Original notation omits the member index on transfer fuel. We explicitly use
each member's fuel at a common feasible arrival epoch. The exponent in image14
is -num(C)/(n_hope+1), including +1 in the denominator. These formulas alone
do not certify continuous-time global transfer optimality or auction convergence.
"""
from dataclasses import replace, fields, is_dataclass
from collections import OrderedDict
import math
import numpy as np
from .fuel_time import evaluate_time_window


_TRANSFER_CACHE = OrderedDict()


def _exact_key(value):
    if isinstance(value, dict):
        return ("mapping",frozenset((_exact_key(k),_exact_key(v)) for k,v in value.items()))
    if isinstance(value, (list,tuple)):
        return (type(value).__name__,tuple(_exact_key(v) for v in value))
    if isinstance(value, np.ndarray):
        return (value.dtype.str, value.shape, value.tobytes())
    if is_dataclass(value):
        return tuple((f.name, _exact_key(getattr(value,f.name))) for f in fields(value))
    return value


def _transfer_scan(agent, hvt, cfg):
    # Auction candidates revisit the exact same physical transfer many times.
    # No rounding, ID-only cache, or reuse after a state/config/fuel change.
    key = (evaluate_time_window, _exact_key(agent), _exact_key(hvt), _exact_key(cfg))
    if key in _TRANSFER_CACHE:
        _TRANSFER_CACHE.move_to_end(key)
        return _TRANSFER_CACHE[key]
    scan = evaluate_time_window(agent,hvt,cfg=cfg)
    _TRANSFER_CACHE[key] = scan
    if len(_TRANSFER_CACHE) > 256:
        _TRANSFER_CACHE.popitem(last=False)
    return scan


def coalition_terms(hvt,members,agents,cfg):
    members=sorted({a for a in members if a in agents and agents[a].alive})
    if not members or not hvt.alive:
        return dict(value=0.,feasible=True,time_sec=0.,costs={},model="contract_literal")
    k1,k2=float(cfg.contract_k1),float(cfg.contract_k2)
    if k1<=0 or k2<0: raise ValueError("contract_k1 must be positive and contract_k2 nonnegative")
    eval_cfg=replace(cfg,fuel_time_weight=k2/k1)
    scans={a:_transfer_scan(agents[a],hvt,eval_cfg).candidates for a in members}
    candidates=[]
    for index,first in enumerate(scans[members[0]]):
        same={a:scans[a][index] for a in members}
        if all(c.feasible for c in same.values()):
            costs={a:k1*c.fuel_mps+k2*c.arrival_time_sec for a,c in same.items()}
            candidates.append((sum(costs.values()),first.arrival_time_sec,costs))
    if not candidates:
        # Explicit finite infeasibility sentinel, not a feasible transfer cost.
        return dict(value=-float(cfg.contract_infeasible_penalty),feasible=False,time_sec=None,costs={},model="contract_literal")
    total,t,costs=min(candidates,key=lambda item:(item[0],item[1]))
    value=(float(hvt.value)-total)*float(hvt.damage_probability)
    return dict(value=value,feasible=True,time_sec=t,costs=costs,model="contract_literal")


def expected_members(hvt,alive_targets,agents):
    n=sum(a.alive for a in agents.values())
    total=sum(float(h.resource_demand) for h in alive_targets if h.alive)
    if total<=0 or hvt.resource_demand<=0 or n<=0:
        raise ValueError("positive resource demand and at least one alive agent required")
    return n*float(hvt.resource_demand)/total


def individual_terms(aid,hvt,assignment,agents,cfg,alive_targets):
    members=[a for a,h in assignment.items() if h==hvt.hvt_id and a in agents and agents[a].alive]
    if aid not in members: members.append(aid)
    coalition=coalition_terms(hvt,members,agents,cfg)
    hope=expected_members(hvt,alive_targets,agents)
    if not coalition["feasible"]:
        return dict(utility=-float(cfg.contract_infeasible_penalty),expected_members=hope,coalition=coalition)
    personal=coalition["costs"][aid]
    utility=coalition["value"]/hope*math.exp(-len(members)/(hope+1.))-personal
    return dict(utility=utility,expected_members=hope,member_count=len(members),personal_cost=personal,coalition=coalition)
