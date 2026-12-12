"""Task-layer manager: allocate and conditionally reallocate (A5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from .auction import run_preference_auction
from .types import (
    AgentSpec,
    CommConfig,
    HVTSpec,
    TaskAssignmentResult,
    TaskLayerConfig,
)


@dataclass
class ReallocationEvent:
    """One A5 dynamic reallocation trigger with before/after evidence."""

    reason: str
    old_assignment: Dict[str, str]
    new_assignment: Dict[str, str]
    old_total_benefit: float
    new_total_benefit: float
    utility_delta: float
    auction_rounds: int
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PerturbationBudgetState:
    """Orbit position perturbation budget (contract A5)."""

    cumulative_m: float = 0.0
    last_step_m: float = 0.0
    exceeded_step: bool = False
    exceeded_cumulative: bool = False
    history: List[Dict[str, float]] = field(default_factory=list)


class TaskLayerManager:
    """Holds the last auction result and decides when to re-run allocation."""

    def __init__(
        self,
        cfg: Optional[TaskLayerConfig] = None,
        comm: Optional[CommConfig] = None,
    ) -> None:
        self.cfg = cfg or TaskLayerConfig()
        self.comm = comm or CommConfig()
        self.last_result: Optional[TaskAssignmentResult] = None
        self._last_agents: Dict[str, AgentSpec] = {}
        self._last_hvts: Dict[str, HVTSpec] = {}
        self._last_comm_mode: Optional[str] = None
        self.perturbation = PerturbationBudgetState()
        self.reallocation_log: List[ReallocationEvent] = []

    def allocate(
        self,
        agents: Sequence[AgentSpec],
        hvts: Sequence[HVTSpec],
        *,
        cfg: Optional[TaskLayerConfig] = None,
        comm: Optional[CommConfig] = None,
        include_baselines: bool = True,
        trigger_reason: str = "initial_allocate",
    ) -> TaskAssignmentResult:
        """Run preference auction and cache the result."""
        use_cfg = cfg or self.cfg
        use_comm = comm or self.comm
        old = self.last_result
        result = run_preference_auction(
            agents,
            hvts,
            cfg=use_cfg,
            comm=use_comm,
            include_baselines=include_baselines,
        )
        if old is not None:
            self.reallocation_log.append(
                ReallocationEvent(
                    reason=trigger_reason,
                    old_assignment=dict(old.assignment),
                    new_assignment=dict(result.assignment),
                    old_total_benefit=float(old.total_benefit),
                    new_total_benefit=float(result.total_benefit),
                    utility_delta=float(result.total_benefit) - float(old.total_benefit),
                    auction_rounds=int(result.auction_rounds),
                )
            )
        self.last_result = result
        self._last_agents = {a.agent_id: _clone_agent(a) for a in agents if a.alive}
        self._last_hvts = {h.hvt_id: _clone_hvt(h) for h in hvts if h.alive}
        self._last_comm_mode = str(use_comm.mode)
        result.reallocation_reason = trigger_reason
        return result

    def apply_orbit_perturbation(
        self,
        agents: Sequence[AgentSpec],
        displacement_by_id: Mapping[str, np.ndarray],
        *,
        cfg: Optional[TaskLayerConfig] = None,
    ) -> PerturbationBudgetState:
        """Apply position perturbations with step/cumulative budgets.

        Displacements exceeding the single-step bound are clipped; exceeding
        the cumulative bound sets ``exceeded_cumulative`` and should trigger
        reallocation via ``maybe_reallocate`` events.
        """
        use_cfg = cfg or self.cfg
        step_max = float(use_cfg.orbit_perturbation_step_max_m)
        cum_max = float(use_cfg.orbit_perturbation_cumulative_max_m)
        step_total = 0.0
        for a in agents:
            raw = displacement_by_id.get(a.agent_id)
            if raw is None:
                continue
            d = np.asarray(raw, dtype=np.float64).reshape(3)
            mag = float(np.linalg.norm(d))
            if use_cfg.enable_orbit_perturbation_budget and mag > step_max:
                d = d * (step_max / mag)
                mag = step_max
                self.perturbation.exceeded_step = True
            a.position = np.asarray(a.position, dtype=np.float64) + d
            step_total += mag
        self.perturbation.last_step_m = step_total
        self.perturbation.cumulative_m += step_total
        if use_cfg.enable_orbit_perturbation_budget:
            if self.perturbation.cumulative_m > cum_max:
                self.perturbation.exceeded_cumulative = True
        self.perturbation.history.append(
            {
                "step_m": step_total,
                "cumulative_m": self.perturbation.cumulative_m,
            }
        )
        return self.perturbation

    def maybe_reallocate(
        self,
        prev: Optional[TaskAssignmentResult],
        agents: Sequence[AgentSpec],
        hvts: Sequence[HVTSpec],
        events: Optional[Mapping[str, Any]] = None,
        *,
        cfg: Optional[TaskLayerConfig] = None,
        comm: Optional[CommConfig] = None,
    ) -> TaskAssignmentResult:
        """Re-run auction when contract A5 triggers fire.

        ``events`` may include:
        - ``hvt_failed`` / ``member_failed``
        - ``topology_changed``
        - ``coalition_unstable``
        - ``perturbation_budget_exceeded``
        """
        use_cfg = cfg or self.cfg
        use_comm = comm or self.comm
        events = dict(events or {})
        prev = prev if prev is not None else self.last_result

        if prev is None or not prev.assignment:
            return self.allocate(
                agents, hvts, cfg=use_cfg, comm=use_comm, trigger_reason="cold_start"
            )

        if self.perturbation.exceeded_cumulative:
            events["perturbation_budget_exceeded"] = True

        reason = _reallocation_reason(
            prev,
            agents,
            hvts,
            events,
            last_agents=self._last_agents,
            last_hvts=self._last_hvts,
            last_comm_mode=self._last_comm_mode,
            cfg=use_cfg,
            comm=use_comm,
        )
        if reason:
            return self.allocate(
                agents,
                hvts,
                cfg=use_cfg,
                comm=use_comm,
                trigger_reason=reason,
            )

        # Evaluate the current assignment with the configured physical model.
        # Do not run a discarded second auction or silently substitute CW.
        alive_agents = {a.agent_id for a in agents if a.alive}
        alive_hvts = {h.hvt_id for h in hvts if h.alive}
        still_valid = all(
            prev.assignment.get(aid) in alive_hvts for aid in alive_agents
        ) and set(prev.assignment.keys()) >= alive_agents
        if still_valid:
            from .auction import _build_result  # noqa: PLC0415
            from .topology import build_comm_graph
            from .distributed_auction import max_unilateral_gain_for_view

            assignment = {aid: prev.assignment[aid] for aid in sorted(alive_agents)}
            result = _build_result(
                assignment,
                [a for a in agents if a.alive],
                [h for h in hvts if h.alive],
                use_cfg,
                auction_rounds=0,
                switch_counts={aid: 0 for aid in assignment},
                random_tokens=dict(prev.random_tokens),
                converged=bool(prev.converged and prev.assignment_origin == "distributed_preference_auction"),
                communication_graph=build_comm_graph(agents,use_comm.mode,use_comm.radius_m,expand_radius=use_comm.expand_radius),
                include_baselines=True,
            )
            alive_by_id = {a.agent_id:a for a in agents if a.alive}
            result.max_unilateral_gain = max((max_unilateral_gain_for_view(aid,assignment,hvts,alive_by_id,use_cfg) for aid in assignment),default=0.)
            result.assignment_origin = prev.assignment_origin
            result.pre_intervention_assignment = dict(prev.pre_intervention_assignment)
            result.intervention_changes = prev.intervention_changes
            if prev.assignment_origin == "engineering_override":
                result.convergence_reason = "held_engineering_override_not_auction_consensus"
            # Utility instability under fixed assignment → reallocate.
            if abs(float(result.total_benefit) - float(prev.total_benefit)) > float(
                use_cfg.reallocate_utility_eps
            ):
                return self.allocate(
                    agents,
                    hvts,
                    cfg=use_cfg,
                    comm=use_comm,
                    trigger_reason="coalition_utility_destabilized",
                )
            if float(getattr(result, "max_unilateral_gain", 0.0)) > float(
                use_cfg.unilateral_gain_tol
            ) + float(use_cfg.reallocate_utility_eps):
                return self.allocate(
                    agents,
                    hvts,
                    cfg=use_cfg,
                    comm=use_comm,
                    trigger_reason="unilateral_stability_broken",
                )
            self.last_result = result
            self._last_agents = {a.agent_id: _clone_agent(a) for a in agents if a.alive}
            self._last_hvts = {h.hvt_id: _clone_hvt(h) for h in hvts if h.alive}
            self._last_comm_mode = str(use_comm.mode)
            result.reallocation_reason = "hold_assignment"
            return result

        refreshed = run_preference_auction(agents,hvts,cfg=use_cfg,comm=use_comm,include_baselines=True)
        self.last_result = refreshed
        self._last_agents = {a.agent_id: _clone_agent(a) for a in agents if a.alive}
        self._last_hvts = {h.hvt_id: _clone_hvt(h) for h in hvts if h.alive}
        self._last_comm_mode = str(use_comm.mode)
        return refreshed


def _clone_agent(a: AgentSpec) -> AgentSpec:
    return AgentSpec(
        agent_id=a.agent_id,
        position=np.asarray(a.position, dtype=np.float64).copy(),
        velocity=np.asarray(a.velocity, dtype=np.float64).copy(),
        fuel=float(a.fuel),
        alive=bool(a.alive),
        combat_capability=float(getattr(a, "combat_capability", 1.0)),
    )


def _clone_hvt(h: HVTSpec) -> HVTSpec:
    return HVTSpec(
        hvt_id=h.hvt_id,
        position=np.asarray(h.position, dtype=np.float64).copy(),
        velocity=np.asarray(h.velocity, dtype=np.float64).copy(),
        value=float(h.value),
        resource_demand=int(h.resource_demand),
        alive=bool(h.alive),
        combat_capability=float(getattr(h, "combat_capability", 1.0)),
        damage_probability=float(getattr(h, "damage_probability", 0.85)),
        weapon_transfer_demand=float(getattr(h, "weapon_transfer_demand", h.resource_demand)),
    )


def _reallocation_reason(
    prev: TaskAssignmentResult,
    agents: Sequence[AgentSpec],
    hvts: Sequence[HVTSpec],
    events: Mapping[str, Any],
    *,
    last_agents: Mapping[str, AgentSpec],
    last_hvts: Mapping[str, HVTSpec],
    last_comm_mode: Optional[str],
    cfg: TaskLayerConfig,
    comm: CommConfig,
) -> str:
    if events.get("hvt_failed") or events.get("member_failed"):
        return "member_or_hvt_failed"
    if events.get("topology_changed") or (
        last_comm_mode is not None and str(comm.mode) != last_comm_mode
    ):
        return "communication_topology_changed"
    if events.get("coalition_unstable"):
        return "coalition_utility_destabilized"
    if events.get("perturbation_budget_exceeded"):
        return "orbit_perturbation_budget_exceeded"

    alive_hvts = [h for h in hvts if h.alive]
    alive_agents = [a for a in agents if a.alive]
    prev_hvt_ids = set(prev.coalitions.keys()) | set(prev.assignment.values())
    curr_hvt_ids = {h.hvt_id for h in alive_hvts}
    if prev_hvt_ids - curr_hvt_ids:
        return "assigned_hvt_lost"
    if curr_hvt_ids - set(last_hvts.keys()):
        return "new_hvt_appeared"

    value_eps = float(cfg.reallocate_value_eps)
    pos_jump = float(cfg.reallocate_pos_jump_m)
    speed_eps = float(cfg.reallocate_speed_eps)
    cap_eps = float(cfg.reallocate_capability_eps)
    fuel_eps = float(cfg.reallocate_fuel_eps)

    for h in alive_hvts:
        prev_h = last_hvts.get(h.hvt_id)
        if prev_h is None:
            return "new_hvt_appeared"
        if abs(float(h.value) - float(prev_h.value)) > value_eps:
            return "hvt_value_changed"
        if abs(
            float(getattr(h, "combat_capability", 1.0))
            - float(getattr(prev_h, "combat_capability", 1.0))
        ) > cap_eps:
            return "hvt_capability_changed"
        if float(np.linalg.norm(h.position - prev_h.position)) > pos_jump:
            return "hvt_position_changed"
        if float(np.linalg.norm(h.velocity - prev_h.velocity)) > speed_eps:
            return "hvt_velocity_changed"
        if int(h.resource_demand) != int(prev_h.resource_demand):
            return "hvt_resource_demand_changed"
        if abs(
            float(getattr(h, "weapon_transfer_demand", h.resource_demand))
            - float(getattr(prev_h, "weapon_transfer_demand", prev_h.resource_demand))
        ) > 1e-6:
            return "hvt_weapon_demand_changed"

    curr_agent_ids = {a.agent_id for a in alive_agents}
    if curr_agent_ids != set(last_agents.keys()):
        return "member_failed_or_joined"
    for a in alive_agents:
        prev_a = last_agents.get(a.agent_id)
        if prev_a is None:
            return "member_failed_or_joined"
        if float(np.linalg.norm(a.position - prev_a.position)) > pos_jump:
            return "agent_position_changed"
        if abs(float(a.fuel) - float(prev_a.fuel)) > fuel_eps:
            return "agent_fuel_changed"
        if abs(
            float(getattr(a, "combat_capability", 1.0))
            - float(getattr(prev_a, "combat_capability", 1.0))
        ) > cap_eps:
            return "agent_capability_changed"

    for aid, hid in prev.assignment.items():
        if aid in curr_agent_ids and hid not in curr_hvt_ids:
            return "assigned_hvt_lost"

    return ""


# Backward-compatible alias used by older tests.
def _needs_reallocation(*args: Any, **kwargs: Any) -> bool:
    # Reconstruct minimal call for legacy unit tests that monkeypatch this.
    if len(args) >= 4:
        prev, agents, hvts, events = args[:4]
        last_agents = kwargs.get("last_agents", {})
        last_hvts = kwargs.get("last_hvts", {})
        cfg = kwargs.get("cfg", TaskLayerConfig())
        reason = _reallocation_reason(
            prev,
            agents,
            hvts,
            events,
            last_agents=last_agents,
            last_hvts=last_hvts,
            last_comm_mode=None,
            cfg=cfg,
            comm=CommConfig(),
        )
        return bool(reason)
    return False
