"""Configurable red attacking behaviours; scenario and solver are separate axes.

These are behaviour policies, not Nash certificates. Blue opponents are never
controlled here. Target identifiers are opaque; ordering uses physical state.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .interface import RedPolicyInput, RedPolicyOutput, ReferenceState, clip_delta_v
from .policies import _attacker_repulsion, _natural_cw_acceleration, _unit


STRATEGIES = {
    "nearest_hvt": ("最近HVT逼近", "2026-05", "逐星选择最近存活HVT"),
    "fuel_constrained": ("燃料约束逼近", "2026-05", "按距离及相对速度估价并保留燃料"),
    "single_target_focus": ("单目标集中", "2026-06", "全队集中指定或最高价值目标"),
    "group_track": ("分组追踪", "2026-06", "按目标资源需求分组并保持成员关系"),
    "priority_switch": ("多HVT优先级切换", "2026-06", "按显式优先级追击，目标失效后切换"),
    "encircle": ("三维围捕", "2026-07", "在倾斜平面成环后同步收圈"),
    "decoy_induction": ("诱饵牵引", "2026-07", "部分进攻星牵引防御星，其余攻击目标"),
    "staged_approach": ("分批逼近", "2026-07", "分波次投入，未到时刻保留推进预算"),
    "fuel_attrition": ("耗敌燃料进攻", "2026-07", "牵引防御星周期转向，达到耗油条件再突击"),
    "adaptive_defense": ("防御态势自适应", "2026-08", "根据防御密度及双方燃料带滞回切换策略"),
}
LIBRARY_VERSION = "1.0-red"


@dataclass
class StrategyConfig:
    focus_hvt: str | None = None
    priority: list[str] = field(default_factory=list)
    groups: dict[str, list[str]] = field(default_factory=dict)
    fuel_reserve_mps: float = 5.0
    fuel_thrust_ratio: float = 0.6
    initial_ring_m: float = 400.0
    assemble_time_s: float = 300.0
    close_time_s: float = 600.0
    decoy_fraction: float = 0.34
    decoy_standoff_m: float = 300.0
    decoy_duration_s: float = 240.0
    adaptive_probe_s: float = 180.0
    wave_size: int = 1
    wave_delay_s: float = 120.0
    attrition_duration_s: float = 400.0
    attrition_period_s: float = 200.0
    defender_fuel_fraction: float = 0.75
    threat_radius_m: float = 1800.0
    high_threat_count: int = 2
    low_fuel_mps: float = 8.0
    switch_hold_s: float = 60.0
    approach_speed_mps: float = 2.5
    velocity_response_s: float = 60.0
    # Optional anticipatory routing around ordinary defenders. Not a new
    # strategy class or a guarantee against an adversarial moving obstacle.
    defender_avoidance_horizon_s: float = 0.0
    defender_avoidance_radius_scale: float = 1.6
    encircle_observed_transition: bool = False
    encircle_radius_tolerance_m: float = 30.0
    encircle_angular_gap_scale: float = 1.25
    encircle_dwell_s: float = 30.0
    encircle_capture_after_blockade: bool = False
    encircle_time_optimization: bool = False
    encircle_target_prediction: str = "constant_velocity"
    encircle_plan_assembly: bool = False
    encircle_plan_retry_s: float = 60.0
    # Opt-in closure candidate. The legacy priority strategy remains the default.
    priority_parallel: bool = False
    priority_parallel_min_initial_fuel_mps: float = 20.0
    # Opt-in repair; the historical strategy clock and leader selection remain reproducible.
    enable_candidate_phase_state: bool = False

    def validate(self) -> None:
        if not isinstance(self.encircle_observed_transition, bool):
            raise ValueError("encircle_observed_transition must be boolean")
        if not isinstance(self.encircle_capture_after_blockade,bool):
            raise ValueError("encircle_capture_after_blockade must be boolean")
        if self.encircle_capture_after_blockade and not self.encircle_observed_transition:
            raise ValueError("capture after blockade requires observed ring transition")
        if not isinstance(self.encircle_time_optimization,bool):raise ValueError("encircle_time_optimization must be boolean")
        if self.encircle_time_optimization and not self.encircle_capture_after_blockade:
            raise ValueError("time optimization requires observed blockade and capture stages")
        if self.encircle_target_prediction not in ("constant_velocity","known_rule"):
            raise ValueError("unsupported encircle target prediction")
        if self.encircle_target_prediction=="known_rule" and not self.encircle_time_optimization:
            raise ValueError("known rule target prediction requires encircle time optimization")
        if not isinstance(self.encircle_plan_assembly,bool):raise ValueError("encircle_plan_assembly must be boolean")
        if self.encircle_plan_assembly and not self.encircle_time_optimization:
            raise ValueError("assembly planning requires encircle time optimization")
        if self.encircle_plan_retry_s<=0:raise ValueError("assembly retry interval must be positive")
        if not isinstance(self.priority_parallel,bool):
            raise ValueError("priority_parallel must be boolean")
        if not isinstance(self.enable_candidate_phase_state,bool):
            raise ValueError("enable_candidate_phase_state must be boolean")
        numeric = set(asdict(self)) - {"focus_hvt", "priority", "groups", "encircle_observed_transition", "encircle_capture_after_blockade", "encircle_time_optimization", "encircle_target_prediction", "encircle_plan_assembly", "priority_parallel", "enable_candidate_phase_state"}
        for key in numeric:
            if isinstance(getattr(self, key), bool) or not isinstance(getattr(self, key), (int, float)):
                raise ValueError(f"{key} must be numeric")
        if self.focus_hvt is not None and not isinstance(self.focus_hvt, str):
            raise ValueError("focus_hvt must be a target ID")
        if not isinstance(self.groups, dict) or any(not isinstance(k, str) or not isinstance(v, list) or any(not isinstance(a, str) for a in v) for k, v in self.groups.items()):
            raise ValueError("groups must map target IDs to lists of attacker IDs")
        for key, val in asdict(self).items():
            if isinstance(val, (int, float)) and (not np.isfinite(val) or val < 0):
                raise ValueError(f"{key} must be finite and nonnegative")
        for key in ("fuel_thrust_ratio", "decoy_fraction", "defender_fuel_fraction"):
            if not 0 <= getattr(self, key) <= 1:
                raise ValueError(f"{key} must be in [0, 1]")
        for key in ("wave_size", "high_threat_count"):
            if isinstance(getattr(self, key), bool) or int(getattr(self, key)) != getattr(self, key) or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.attrition_period_s <= 0 or self.close_time_s <= 0:
            raise ValueError("period and closing duration must be positive")
        if not isinstance(self.priority, list) or any(not isinstance(x, str) for x in self.priority):
            raise ValueError("priority must be a list of target IDs")
        if len(set(self.priority)) != len(self.priority):
            raise ValueError("priority contains duplicate IDs")
        members = [a for group in self.groups.values() for a in group]
        if len(set(members)) != len(members):
            raise ValueError("an attacker cannot belong to two explicit groups")


def _physical_key(c):
    return (*np.asarray(c.position).tolist(), *np.asarray(c.velocity).tolist(), c.craft_id)


class LibraryRedPolicy:
    def __init__(self, name: str, config: StrategyConfig):
        if name not in STRATEGIES:
            raise ValueError(f"unknown red strategy {name!r}; choose {list(STRATEGIES)}")
        config.validate()
        self.name, self.config = name, config
        self.reset()

    def reset(self) -> None:
        self._groups: dict[str, str] = {}
        self._target_signature: tuple = ()
        self._defender_initial_fuel: dict[str, float] = {}
        self._selected = "nearest_hvt"
        self._last_switch = -float("inf")
        self._rank: dict[str, int] = {}
        self._capture_leaders: dict[str, str] = {}
        self._tactical_started: float | None = None
        self._adaptive_context = None
        self._pending_context = None
        self._pending_context_since = 0.
        self._avoidance_directions: dict[tuple[str, str], np.ndarray] = {}
        self._encircle_progress: dict[str, dict] = {}
        self._initial_attacker_fuel: dict[str, float] = {}
        self._target_phase_state: dict[str, dict] = {}

    def _plan_ring(self,members,target,radius,inp):
        from .formation_time import plan_ring_transfer
        from .encirclement_progress import RING_E1,RING_E2
        from scipy.optimize import linear_sum_assignment
        directions=np.array([np.cos(2*np.pi*i/len(members))*RING_E1+
                 np.sin(2*np.pi*i/len(members))*RING_E2 for i in range(len(members))])
        costs=np.array([[np.linalg.norm(a.position-target.position-radius*d)**2 for d in directions] for a in members])
        row,col=linear_sum_assignment(costs)
        slots={members[i].craft_id:directions[j].copy() for i,j in zip(row,col)}
        limits=inp.execution_limits
        effective_cap=min(inp.max_impulse,limits.get("max_accel",inp.max_impulse/inp.dt)*inp.dt)
        plan=plan_ring_transfer({a.craft_id:np.r_[a.position,a.velocity] for a in members},
            {a.craft_id:a.fuel for a in members},np.r_[target.position,target.velocity],
            {cid:radius*d for cid,d in slots.items()},mean_motion=inp.mean_motion,dt=inp.dt,max_impulse=effective_cap,
            candidate_times=np.arange(2,21)*3*inp.dt,
            safety_distance=limits.get("planning_safety_distance",inp.safety_distance),
            opponents={d.craft_id:np.r_[d.position,d.velocity] for d in inp.defenders.values() if d.alive},
            opponent_clearance=limits.get("opponent_clearance",.75*inp.safety_distance),
            max_range=limits.get("max_range",np.inf),integration_step_s=limits.get("integration_step_s",1.),
            target_forecast=inp.predicted_blue_states.get(target.craft_id) if self.config.encircle_target_prediction=="known_rule" else None)
        plan["planning_epoch_s"]=inp.time
        plan["target_prediction_model"]=inp.blue_prediction_model if self.config.encircle_target_prediction=="known_rule" else "constant_velocity"
        plan["slot_assignment_rule"]="minimum squared travel at planning epoch; not all-assignment time optimum"
        return plan,slots

    def _observed_ring_progress(self, attackers, by_id, assignments, inp):
        from .encirclement_progress import measure_ring
        result = {}
        for target_id, target in by_id.items():
            members=[a for a in attackers if assignments[a.craft_id]==target_id]
            if not members:
                continue
            signature=tuple(sorted(a.craft_id for a in members))
            state=self._encircle_progress.get(target_id)
            if state is None or state["members"]!=signature:
                state={"members":signature,"ready_since":None,"close_start":None,
                       "capture_ready_since":None,"capture_member":None,"capture_selection":None,"time_plan":None,
                       "assembly_plan":None,"assembly_attempts":0}
                self._encircle_progress[target_id]=state
            radius=self.config.initial_ring_m
            close_complete=False
            if self.config.encircle_capture_after_blockade or self.config.enable_candidate_phase_state:
                # A terminal ring outside capture radius cannot itself finish
                # interception. Preserve room for a centre strike by one member.
                support_radius=max(2*inp.safety_distance,.8*inp.capture_radius)
                if support_radius>radius:
                    raise ValueError("initial encircle radius is smaller than the safe support radius")
                if state["close_start"] is not None:
                    duration=state["time_plan"]["duration_s"] if state["time_plan"] and state["time_plan"]["found"] else self.config.close_time_s
                    fraction=float(np.clip((inp.time-state["close_start"])/duration,0,1))
                    radius=(1-fraction)*radius+fraction*support_radius
                    close_complete=fraction>=1
            metrics=measure_ring([a.position for a in members],target.position,radius,
                                 elapsed_times=np.full(len(members),inp.time))
            ready=(len(members)>=3 and metrics["max_radius_error_m"]<=self.config.encircle_radius_tolerance_m
                   and metrics["max_plane_error_m"]<=self.config.encircle_radius_tolerance_m
                   and metrics["max_angular_gap_rad"]<=self.config.encircle_angular_gap_scale*2*np.pi/len(members)
                   and metrics["min_pair_distance_m"]>=inp.safety_distance)
            if state["close_start"] is None:
                if ready:
                    if state["ready_since"] is None: state["ready_since"]=inp.time
                    if inp.time-state["ready_since"]>=self.config.encircle_dwell_s: state["close_start"]=inp.time
                else:
                    state["ready_since"]=None
            if self.config.encircle_plan_assembly and state["close_start"] is None and not ready and len(members)>=3:
                previous=state["assembly_plan"]
                retry_at=-np.inf if previous is None else previous["planning_epoch_s"]+(
                    previous["duration_s"] if previous["found"] else 0)+self.config.encircle_plan_retry_s
                if inp.time>=retry_at:
                    plan,slots=self._plan_ring(members,target,self.config.initial_ring_m,inp)
                    state["assembly_plan"]=plan;state["assembly_attempts"]+=1
                    if plan["found"]:state["optimized_slot_directions"]=slots
            if self.config.encircle_time_optimization and state["close_start"] is not None and state["time_plan"] is None:
                state["time_plan"],state["optimized_slot_directions"]=self._plan_ring(members,target,support_radius,inp)
            if self.config.enable_candidate_phase_state and state["capture_member"] is not None:
                chosen=next((a for a in members if a.craft_id==state["capture_member"]),None)
                if chosen is None or chosen.status!="active" or chosen.fuel<=1e-12:
                    state["capture_member"]=None;state["capture_ready_since"]=None
            if (self.config.encircle_capture_after_blockade or self.config.enable_candidate_phase_state) and close_complete and state["capture_member"] is None:
                if ready:
                    if state["capture_ready_since"] is None:state["capture_ready_since"]=inp.time
                    if inp.time-state["capture_ready_since"]>=self.config.encircle_dwell_s:
                        from .encirclement_progress import select_capture_member
                        eligible=[a for a in members if a.status=="active" and a.fuel>1e-12] if self.config.enable_candidate_phase_state else members
                        if eligible:
                            chosen,selection=select_capture_member(eligible,target,inp.defenders.values(),self.config.approach_speed_mps)
                            state["capture_member"]=chosen.craft_id
                            state["capture_selection"]=selection
                else:
                    state["capture_ready_since"]=None
            result[target_id]={**metrics,"observed_ring_ready":bool(ready),
                               "ready_since_s":state["ready_since"],"close_start_s":state["close_start"],
                               "reference_radius_m":float(radius),"capture_member":state["capture_member"],
                               "capture_selection":state["capture_selection"],
                               "assembly_plan":None if state["assembly_plan"] is None else {k:v for k,v in state["assembly_plan"].items() if k not in ("states","controls","target_states")},
                               "assembly_attempts":state["assembly_attempts"],
                               "time_plan":None if state["time_plan"] is None else {k:v for k,v in state["time_plan"].items() if k not in ("states","controls","target_states")},
                               "capture_ready_since_s":state["capture_ready_since"]}
        return result

    def _route_defenders(self, a, inp, position, velocity):
        cfg = self.config
        horizon = cfg.defender_avoidance_horizon_s
        if horizon <= 0:
            return position, velocity, None
        radius = cfg.defender_avoidance_radius_scale * inp.safety_distance
        threats = []
        for d in inp.defenders.values():
            if not d.alive:
                continue
            r = a.position - d.position
            v = velocity - d.velocity
            speed2 = float(v @ v)
            if speed2 <= 1e-12:
                continue
            arrival = -float(r @ v)/speed2
            if not 0 < arrival <= horizon:
                continue
            closest = r + v*arrival
            if np.linalg.norm(closest) < radius:
                threats.append((arrival, _physical_key(d), d, closest, v))
        if not threats:
            return position, velocity, None
        arrival, _, defender, closest, relative_velocity = min(threats, key=lambda x: (x[0],x[1]))
        key = (a.craft_id, defender.craft_id)
        direction = self._avoidance_directions.get(key)
        axis = _unit(relative_velocity)
        if direction is None:
            direction = closest - axis*float(closest@axis)
            if np.linalg.norm(direction) < .1*radius:
                # Deterministic 3-D flank for a head-on encounter, with no ID
                # semantics. Keep it over the encounter to prevent side flips.
                basis = np.eye(3)[int(np.argmin(np.abs(axis)))]
                direction = np.cross(axis,basis)
            direction = _unit(direction)
            self._avoidance_directions[key] = direction.copy()
        # The reference is a waypoint beyond the predicted closest approach;
        # ordinary target assignment and strategy phase are preserved.
        normal = _unit(direction-axis*float(direction@axis), direction)
        shift = max(0.,radius-float(closest@normal))*normal
        corrected = velocity + shift/max(arrival,cfg.velocity_response_s,inp.dt)
        waypoint = a.position + corrected*max(arrival,inp.dt)
        return waypoint, corrected, {"defender_id":defender.craft_id,
            "nominal_time_to_closest_s":float(arrival),"clearance_reference_m":float(radius),
            "forecast_model":"constant_relative_velocity", "safety_guarantee":False}

    def _mode(self, inp, attackers, targets):
        if self.name != "adaptive_defense":
            return self.name, "explicit_strategy"
        cfg = self.config
        # Exhausted defenders remain collision obstacles, but cannot respond to
        # a propulsion-based decoy. Do not waste a tactical probe on them.
        density = sum(d.alive and d.status=="active" and d.fuel>1e-12 and any(
            np.linalg.norm(d.position - t.position) < cfg.threat_radius_m for t in targets) for d in inp.defenders.values())
        level = 2 if density >= cfg.high_threat_count else 1 if density else 0
        context = (tuple(sorted(t.craft_id for t in targets)),level)
        if self._adaptive_context is None:
            self._adaptive_context = context
        elif context != self._adaptive_context:
            if context != self._pending_context:
                self._pending_context, self._pending_context_since = context, inp.time
            if inp.time-self._pending_context_since >= cfg.switch_hold_s:
                self._adaptive_context = context
                self._pending_context = None
                self._tactical_started = None
        else:
            self._pending_context = None
        # A completed probe remains bounded until a sustained new situation.
        level = self._adaptive_context[1]
        fuel = np.mean([a.fuel for a in attackers]) if attackers else 0.0
        if fuel <= cfg.low_fuel_mps:
            candidate, reason = "fuel_constrained", "low_attacker_fuel"
        elif self._tactical_started is not None and inp.time-self._tactical_started >= cfg.adaptive_probe_s:
            candidate, reason = "nearest_hvt", "bounded_tactical_phase_complete"
        elif level == 2:
            candidate, reason = "decoy_induction", "dense_defense"
        elif level == 1:
            candidate, reason = "staged_approach", "moderate_defense"
        else:
            candidate, reason = "nearest_hvt", "sparse_defense"
        if candidate != self._selected and inp.time - self._last_switch >= cfg.switch_hold_s:
            self._selected, self._last_switch = candidate, inp.time
        if self._selected in ("decoy_induction", "staged_approach") and self._tactical_started is None:
            self._tactical_started = inp.time
        return self._selected, reason if self._selected == candidate else "minimum_dwell"

    def _assign(self, attackers, targets, mode):
        cfg = self.config
        by_id = {t.craft_id: t for t in targets}
        priority = [by_id[t] for t in cfg.priority if t in by_id]
        priority += sorted((t for t in targets if t.craft_id not in cfg.priority), key=lambda t: (-t.value, *_physical_key(t)))
        focus = by_id.get(cfg.focus_hvt) or priority[0]
        if (mode == "priority_switch" and cfg.priority_parallel and len(priority) >= 2
                and len(attackers) >= 3 and self._initial_attacker_fuel
                and np.mean(list(self._initial_attacker_fuel.values())) >= cfg.priority_parallel_min_initial_fuel_mps):
            # Keep two craft on the highest-priority HVT and send the nearest
            # spare craft to the next one. This is still priority allocation:
            # loss of either target causes an immediate reassignment.
            secondary = min(attackers, key=lambda a: (
                np.linalg.norm(a.position-priority[1].position), _physical_key(a)))
            return {a.craft_id: (priority[1].craft_id if a.craft_id == secondary.craft_id
                    else priority[0].craft_id) for a in attackers}
        if mode == "group_track":
            signature = tuple(sorted((t.craft_id,t.resource_demand) for t in targets))
            alive_ids = {a.craft_id for a in attackers}
            if signature != self._target_signature or set(self._groups) != alive_ids:
                ordered = sorted(targets, key=_physical_key)
                weights = np.array([max(t.resource_demand, 1) for t in ordered], dtype=float)
                counts = np.zeros(len(ordered), dtype=int)
                self._groups = {}
                explicit = {a: t for t, members in cfg.groups.items() if t in by_id for a in members}
                for a in attackers:
                    if a.craft_id in explicit:
                        idx = next(i for i, t in enumerate(ordered) if t.craft_id == explicit[a.craft_id])
                    else:
                        idx = min(range(len(ordered)), key=lambda i: (counts[i] / weights[i], np.linalg.norm(a.position-ordered[i].position), _physical_key(ordered[i])))
                    self._groups[a.craft_id] = ordered[idx].craft_id
                    counts[idx] += 1
                self._target_signature = signature
            return dict(self._groups)
        result = {}
        for a in attackers:
            if mode == "nearest_hvt":
                t = min(targets, key=lambda t: (np.linalg.norm(t.position-a.position), _physical_key(t)))
            elif mode == "fuel_constrained":
                t = min(targets, key=lambda t: (np.linalg.norm(t.velocity-a.velocity) + np.linalg.norm(t.position-a.position)/240., _physical_key(t)))
            elif mode == "priority_switch":
                t = priority[0]
            else:
                t = focus
            result[a.craft_id] = t.craft_id
        return result

    def compute(self, inp: RedPolicyInput) -> RedPolicyOutput:
        cfg = self.config
        if cfg.encircle_time_optimization and inp.execution_backend!="cw":
            raise ValueError("formation time planning currently requires CW execution")
        attackers = sorted((a for a in inp.attackers.values() if a.alive), key=_physical_key)
        for a in attackers:
            self._initial_attacker_fuel.setdefault(a.craft_id, a.fuel)
        for a in attackers:
            self._rank.setdefault(a.craft_id, len(self._rank))
        attackers.sort(key=lambda a: self._rank[a.craft_id])
        targets = sorted((t for t in (inp.hvts or {inp.hvt.craft_id: inp.hvt}).values() if t.alive), key=_physical_key)
        if cfg.encircle_target_prediction=="known_rule" and any(t.craft_id not in inp.predicted_blue_states for t in targets):
            raise ValueError("known rule target prediction requires sampled target forecasts")
        actions = {a.craft_id: np.zeros(3) for a in attackers}
        output = RedPolicyOutput(actions, {}, {}, {}, {})
        if not targets:
            output.meta["_behavior_library"] = {"strategy": self.name, "reason": "no_live_target", "version": LIBRARY_VERSION}
            return output
        for d in inp.defenders.values():
            self._defender_initial_fuel.setdefault(d.craft_id, d.fuel)
        mode, reason = self._mode(inp, attackers, targets)
        phase_time = max(0.,inp.time-self._tactical_started) if self.name=="adaptive_defense" and self._tactical_started is not None else inp.time
        assignments = self._assign(attackers, targets, mode)
        output.assignments = assignments
        by_id = {t.craft_id: t for t in targets}
        observed_ring=cfg.encircle_observed_transition or cfg.enable_candidate_phase_state
        if cfg.enable_candidate_phase_state:
            self._target_phase_state={k:v for k,v in self._target_phase_state.items() if k in by_id}
            for tid in set(assignments.values()):
                members=tuple(sorted(a.craft_id for a in attackers if assignments[a.craft_id]==tid))
                signature=(mode,members)
                old=self._target_phase_state.get(tid)
                if old is None or old['signature']!=signature:
                    self._target_phase_state[tid]={'signature':signature,'start_s':inp.time,
                        'reason':'new_target' if old is None else 'mode_or_members_changed'}
        ring_progress = self._observed_ring_progress(attackers,by_id,assignments,inp) if mode=="encircle" and observed_ring else {}
        initial = sum(self._defender_initial_fuel.values())
        remaining = sum(d.fuel for d in inp.defenders.values())
        maneuvering_defenders = [d for d in inp.defenders.values() if d.alive and d.status=="active" and d.fuel>1e-12]
        fuel_fraction = remaining / initial if initial > 0 else 0.0
        # An inclined circle is genuinely 3-D while preserving exact radius.
        e1, e2 = np.array([1., 0., 0.]), np.array([0., 0.8, 0.6])
        for idx, a in enumerate(attackers):
            t = by_id[assignments[a.craft_id]]
            peers = [b for b in attackers if assignments[b.craft_id] == t.craft_id]
            clock=self._target_phase_state.get(t.craft_id) if cfg.enable_candidate_phase_state else None
            local_phase_time=max(0.,inp.time-clock['start_s']) if clock else phase_time
            if mode in {"single_target_focus", "group_track", "priority_switch"}:
                leader = self._capture_leaders.get(t.craft_id)
                eligible=[b for b in peers if b.status=='active' and b.fuel>1e-12] if cfg.enable_candidate_phase_state else peers
                peer_ids = {b.craft_id for b in eligible}
                if leader not in peer_ids:
                    leader = min(
                        eligible or peers,
                        key=lambda b: (
                            np.linalg.norm(b.position-t.position),
                            _physical_key(b),
                        ),
                    ).craft_id
                    self._capture_leaders[t.craft_id] = leader
                # Keep the craft already closest to the capture axis in slot 0.
                # When another HVT disappears, newly reassigned members must not
                # demote that near-capture craft to a permanent flank waypoint.
                peers.sort(key=lambda b: (b.craft_id != leader, self._rank[b.craft_id]))
            slot = next(i for i, b in enumerate(peers) if b.craft_id == a.craft_id)
            cap, reserve = min(inp.max_impulse,inp.execution_limits.get("max_accel",inp.max_impulse/inp.dt)*inp.dt), 0.0
            intent, phase = "intercept", "approach"
            pos, vel, acc = t.position.copy(), t.velocity.copy(), np.zeros(3)
            if (mode=="encircle" and cfg.encircle_target_prediction=="known_rule"
                    and (self._encircle_progress.get(t.craft_id,{}).get("close_start") is not None
                         or (self._encircle_progress.get(t.craft_id,{}).get("assembly_plan") or {}).get("found",False))):
                forecast=inp.predicted_blue_states[t.craft_id]
                acc=(forecast[1,3:]-t.velocity)/inp.dt
            if mode == "fuel_constrained":
                reserve = cfg.fuel_reserve_mps
                cap *= cfg.fuel_thrust_ratio
            if mode == "encircle":
                close_start=ring_progress.get(t.craft_id,{}).get("close_start_s") if observed_ring else cfg.assemble_time_s
                fraction = 0. if close_start is None else np.clip((inp.time-close_start)/cfg.close_time_s, 0, 1)
                radius = (1-fraction)*cfg.initial_ring_m + fraction*max(inp.capture_radius*.8, inp.safety_distance*.65)
                capture_member=None
                if cfg.encircle_capture_after_blockade or cfg.enable_candidate_phase_state:
                    radius=ring_progress[t.craft_id]["reference_radius_m"]
                    capture_member=ring_progress[t.craft_id]["capture_member"]
                theta = 2*np.pi*slot/max(len(peers), 1)
                direction=self._encircle_progress.get(t.craft_id,{}).get("optimized_slot_directions",{}).get(a.craft_id)
                pos += radius*(np.cos(theta)*e1 + np.sin(theta)*e2 if direction is None else direction)
                phase, intent = ("assemble" if fraction == 0 else "close"), "encirclement"
                if capture_member is not None:
                    phase="capture" if a.craft_id==capture_member else "support_blockade"
                    if a.craft_id==capture_member:
                        pos=t.position.copy()
                        intent="intercept"
            elif mode == "staged_approach" and local_phase_time < (self._rank[a.craft_id]//cfg.wave_size)*cfg.wave_delay_s:
                cap = 0.0
                phase, intent = "waiting_wave", "hold"
                pos, vel = a.position.copy(), a.velocity.copy()
            elif mode in ("decoy_induction", "fuel_attrition"):
                decoys = int(np.ceil(len(attackers)*cfg.decoy_fraction))
                lure = idx < decoys and bool(maneuvering_defenders)
                if mode == "decoy_induction":
                    lure = lure and local_phase_time < cfg.decoy_duration_s
                if mode == "fuel_attrition":
                    lure = lure and (local_phase_time if cfg.enable_candidate_phase_state else inp.time) < cfg.attrition_duration_s and fuel_fraction > cfg.defender_fuel_fraction
                if lure:
                    d = min(maneuvering_defenders, key=lambda d: np.linalg.norm(d.position-a.position))
                    away = _unit(d.position-t.position, e1)
                    theta = 2*np.pi*local_phase_time/cfg.attrition_period_s
                    offset = cfg.decoy_standoff_m*(away + .5*np.sin(theta)*e2)
                    pos, vel = d.position+offset, d.velocity + cfg.decoy_standoff_m*np.pi/cfg.attrition_period_s*np.cos(theta)*e2
                    phase, intent = "lure_defender", "pursuit"
                else:
                    phase = "strike"
            # Preserve distinct flanks for converging peers. Nearest HVT remains
            # an independent baseline; concentrated modes use a capture-axis leader.
            if phase in ("approach", "strike") and mode != "nearest_hvt" and slot:
                pos += 1.2*inp.safety_distance*((-1)**slot*e1 + .3*slot*e2)
            usable = max(0., a.fuel-reserve)
            cap = min(cap, usable)
            # Braking-distance guidance. Saturated position PD can build a large
            # closing velocity and miss a moving HVT; compensate CW at the
            # actual craft state, not at a distant reference state.
            error = pos-a.position
            distance = float(np.linalg.norm(error))
            speed = min(cfg.approach_speed_mps, np.sqrt(max(0., .7*cap/max(inp.dt,1e-9)*distance)))
            # Keep waypoint motion (vel) distinct from the craft's desired closing
            # velocity. Stage-reference mode must not treat closing speed as the
            # reference point's own motion.
            target_motion_velocity = np.asarray(vel, dtype=np.float64).reshape(3).copy()
            desired_velocity = vel + speed*_unit(error)
            pos, desired_velocity, avoidance = self._route_defenders(a,inp,pos,desired_velocity)
            acceleration = (acc - _natural_cw_acceleration(a.position,a.velocity,inp.mean_motion)
                + (desired_velocity-a.velocity)/max(cfg.velocity_response_s,inp.dt)
                + _attacker_repulsion(a,attackers,inp.safety_distance))
            dv = acceleration*inp.dt
            details = {"behavior_strategy": self.name, "selected_strategy": mode,
                "strategy_phase_elapsed_s": float(local_phase_time),
                "strategy_phase": phase, "selection_reason": reason,
                "target_id": t.craft_id, "preserve_behavior_reference": True,
                "behavior_control_cap_mps": float(cap), "fuel_reserve_mps": reserve,
                "defender_fuel_fraction": float(fuel_fraction),
                "target_motion_velocity": target_motion_velocity.copy(),
                "desired_closing_velocity": np.asarray(desired_velocity, dtype=np.float64).reshape(3).copy(),
                "desired_closing_speed_mps": float(speed),
                "stage_role": (
                    "capture_member" if phase == "capture" else
                    "support_blockade" if phase == "support_blockade" else
                    "lure" if phase == "lure_defender" else
                    "strike" if phase == "strike" else
                    "main_axis" if phase in ("approach", "strike") and slot == 0 else
                    "flank" if phase in ("approach", "strike") and slot else
                    "assemble" if phase == "assemble" else
                    "close" if phase == "close" else
                    phase
                )}
            if clock:
                details['strategy_phase_start_s']=float(clock['start_s'])
                details['strategy_phase_reset_reason']=clock['reason']
            if avoidance is not None:
                details["defender_avoidance"] = avoidance
            if t.craft_id in ring_progress:
                details["encirclement_actual_state"] = ring_progress[t.craft_id]
                progress=self._encircle_progress[t.craft_id]
                assembly=progress["close_start"] is None
                plan=progress.get("assembly_plan" if assembly else "time_plan")
                if plan and plan["found"]:
                    index=int(round((inp.time-plan["planning_epoch_s"])/inp.dt))
                    if 0<=index<len(plan["controls"][a.craft_id]):
                        trajectory=plan["states"][a.craft_id][index:]
                        planned=trajectory[0]
                        pos,desired_velocity=planned[:3].copy(),planned[3:].copy()
                        dv=plan["controls"][a.craft_id][index].copy()
                        dv+=((pos-a.position)*.002+(desired_velocity-a.velocity)*.2)
                        acc=_natural_cw_acceleration(planned[:3],planned[3:],inp.mean_motion)+plan["controls"][a.craft_id][index]/inp.dt
                        details["planned_reference_trajectory"]=trajectory.copy()
                        details["planned_reference_dt_s"]=inp.dt
                        details["assembly_plan_reference_active" if assembly else "time_plan_reference_active"]=True
                        # Explicit plan states already couple waypoint motion and
                        # desired craft velocity; keep both fields for diagnostics.
                        details["target_motion_velocity"]=planned[3:].copy()
                        details["desired_closing_velocity"]=desired_velocity.copy()
            details["desired_closing_velocity"]=np.asarray(desired_velocity,dtype=np.float64).reshape(3).copy()
            output.actions_dv[a.craft_id] = clip_delta_v(dv, usable, cap)
            output.behavior_labels[a.craft_id] = intent
            # The action layer must receive the same closing-velocity objective
            # as guidance. Passing only target velocity tells a short-horizon
            # optimizer to stop closing while it is still kilometres away.
            output.reference_states[a.craft_id] = ReferenceState(t.craft_id, intent, pos, desired_velocity, acc, metadata=details)
            output.meta[a.craft_id] = dict(details)
        output.meta["_behavior_library"] = {"strategy": self.name, "selected_strategy": mode,
            "selection_reason": reason, "version": LIBRARY_VERSION, "config": asdict(cfg)}
        return output


def create_behavior_strategy(name: str, parameters: dict[str, Any] | None = None) -> LibraryRedPolicy:
    return LibraryRedPolicy(name, StrategyConfig(**(parameters or {})))


def strategy_manifest() -> dict:
    return {"version": LIBRARY_VERSION, "team": "red", "blue_control": "rules",
        "strategies": [{"id": k, "name": v[0], "month": v[1], "definition": v[2]} for k, v in STRATEGIES.items()],
        "default_parameters": asdict(StrategyConfig()), "contract_completion_claimed": False}
