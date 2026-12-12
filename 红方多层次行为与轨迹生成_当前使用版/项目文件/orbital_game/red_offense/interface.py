"""Public 3-D policy interface for red attacking spacecraft."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Protocol, Tuple, runtime_checkable

import numpy as np

from .types import Behavior


@dataclass(frozen=True)
class CraftView:
    craft_id: str
    team: str
    role: str
    is_hvt: bool
    position: np.ndarray
    velocity: np.ndarray
    fuel: float
    status: str
    value: float = 1.0
    resource_demand: int = 1

    @property
    def alive(self) -> bool:
        return self.status in ("active", "fuel_depleted")


@dataclass(frozen=True)
class RedPolicyInput:
    """A team-level observation presented once per control step."""

    attackers: Dict[str, CraftView]
    defenders: Dict[str, CraftView]
    hvt: CraftView
    behavior: Behavior
    step: int
    time: float
    dt: float
    mean_motion: float
    max_impulse: float
    capture_radius: float
    safety_distance: float
    periodic_reference: Optional[dict] = None
    hvts: Dict[str, CraftView] = field(default_factory=dict)
    enable_contract_layers: bool = False
    hvt_failed_ids: Tuple[str, ...] = ()
    events_this_step: Tuple[dict, ...] = ()
    execution_limits: Dict[str, float] = field(default_factory=dict)
    execution_backend: str = "cw"
    predicted_blue_states: Dict[str, np.ndarray] = field(default_factory=dict)
    blue_prediction_model: str = "none"
    known_target_accelerations: Dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class RedPolicyOutput:
    """Behaviour-layer references plus the original rule-control baseline."""

    actions_dv: Dict[str, np.ndarray]
    assignments: Dict[str, str]
    behavior_labels: Dict[str, str]
    meta: Dict[str, dict] = field(default_factory=dict)
    reference_states: Dict[str, "ReferenceState"] = field(default_factory=dict)


@dataclass(frozen=True)
class ReferenceState:
    """Typed behaviour output consumed by the trajectory action layer."""

    target_id: str
    intent: str
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    phase: Optional[float] = None
    metadata: Dict[str, object] = field(default_factory=dict)


@runtime_checkable
class RedOffensePolicy(Protocol):
    name: str

    def compute(self, inp: RedPolicyInput) -> RedPolicyOutput:
        ...


def _view(craft_id: str, data: Mapping[str, object]) -> CraftView:
    pos = np.asarray(data["pos"], dtype=np.float64)
    vel = np.asarray(data["vel"], dtype=np.float64)
    if pos.shape != (3,) or vel.shape != (3,):
        raise ValueError(f"observation for {craft_id!r} must contain 3-D pos and vel")
    if not np.all(np.isfinite(pos)) or not np.all(np.isfinite(vel)):
        raise ValueError(f"observation for {craft_id!r} contains non-finite state")
    return CraftView(
        craft_id=craft_id,
        team=str(data["team"]),
        role=str(data["role"]),
        is_hvt=bool(data["is_hvt"]),
        position=pos.copy(),
        velocity=vel.copy(),
        fuel=float(data["fuel"]),
        status=str(data["status"]),
        value=float(data.get("value", 1.0)),
        resource_demand=int(data.get("resource_demand", 1)),
    )


def parse_policy_input(
    obs: Mapping[str, object],
    *,
    behavior: Behavior,
    dt: float,
    mean_motion: float,
    max_impulse: float,
    capture_radius: float,
    safety_distance: float,
    periodic_reference: Optional[dict] = None,
    enable_contract_layers: bool = False,
    hvt_failed_ids: Optional[Tuple[str, ...]] = None,
    events_this_step: Optional[Tuple[dict, ...]] = None,
    execution_limits: Optional[Mapping[str, float]] = None,
    execution_backend: str = "cw",
) -> RedPolicyInput:
    """Convert an environment observation to the stable red-policy contract."""

    red_raw = obs.get("red", {})
    blue_raw = obs.get("blue", {})
    if not isinstance(red_raw, Mapping) or not isinstance(blue_raw, Mapping):
        raise ValueError("observation red/blue entries must be mappings")
    attackers = {
        craft_id: _view(craft_id, data)
        for craft_id, data in red_raw.items()
        if isinstance(data, Mapping) and str(data.get("role")) == "red_attacker"
    }
    defenders = {
        craft_id: _view(craft_id, data)
        for craft_id, data in blue_raw.items()
        if isinstance(data, Mapping) and str(data.get("role")) == "blue_defender"
    }
    hvt_dict = {
        craft_id: _view(craft_id, data)
        for craft_id, data in blue_raw.items()
        if isinstance(data, Mapping) and bool(data.get("is_hvt"))
    }
    if not hvt_dict:
        raise ValueError("observation must contain at least one blue HVT, found 0")
    preferred = obs.get("hvt_id")
    if isinstance(preferred, str) and preferred in hvt_dict:
        primary = hvt_dict[preferred]
    else:
        primary = hvt_dict[sorted(hvt_dict)[0]]
    failed = hvt_failed_ids
    if failed is None:
        raw_failed = obs.get("hvt_failed_ids", ())
        if isinstance(raw_failed, (list, tuple)):
            failed = tuple(str(item) for item in raw_failed)
        else:
            failed = ()
    events = events_this_step
    if events is None:
        raw_events = obs.get("events_this_step", ())
        if isinstance(raw_events, (list, tuple)):
            events = tuple(dict(item) if isinstance(item, Mapping) else {"detail": item} for item in raw_events)
        else:
            events = ()
    return RedPolicyInput(
        attackers=attackers,
        defenders=defenders,
        hvt=primary,
        behavior=behavior,
        step=int(obs.get("step", 0)),
        time=float(obs.get("time", 0.0)),
        dt=float(dt),
        mean_motion=float(mean_motion),
        max_impulse=float(max_impulse),
        capture_radius=float(capture_radius),
        safety_distance=float(safety_distance),
        periodic_reference=periodic_reference,
        hvts=hvt_dict,
        enable_contract_layers=bool(enable_contract_layers),
        hvt_failed_ids=failed,
        events_this_step=events,
        execution_limits=dict(execution_limits or {}),
        execution_backend=execution_backend,
    )


def clip_delta_v(delta_v: np.ndarray, fuel: float, max_impulse: float) -> np.ndarray:
    """Clip a 3-D delta-v by both per-step impulse and remaining fuel."""

    dv = np.asarray(delta_v, dtype=np.float64)
    if dv.shape != (3,) or not np.all(np.isfinite(dv)):
        raise ValueError("delta-v command must be a finite 3-D vector")
    cap = max(0.0, min(float(fuel), float(max_impulse)))
    norm = float(np.linalg.norm(dv))
    if norm <= cap:
        return dv.copy()
    if norm <= 1e-12 or cap <= 0.0:
        return np.zeros(3, dtype=np.float64)
    return dv * (cap / norm)


def delta_v_to_acceleration(delta_v: np.ndarray, dt: float, max_accel: float) -> np.ndarray:
    """Convert an impulse command to the environment's ZOH acceleration."""

    if dt <= 0.0 or max_accel <= 0.0:
        raise ValueError("dt and max_accel must be positive")
    accel = np.asarray(delta_v, dtype=np.float64).reshape(3) / dt
    norm = float(np.linalg.norm(accel))
    if norm > max_accel:
        accel *= max_accel / norm
    return accel
