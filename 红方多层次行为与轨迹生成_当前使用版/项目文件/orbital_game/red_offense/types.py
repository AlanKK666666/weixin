"""Strict scenario schema and runtime types for red-offense experiments."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


SCHEMA_VERSION = "1.0"
SUPPORTED_SCHEMA_VERSIONS = frozenset({"1.0", "1.1"})


class Behavior(str, Enum):
    """Supported complete two-sided scenario behaviours."""

    CONFRONT = "confront"
    ORBIT_HOLD = "orbit_hold"
    NOMINAL_HOLD = "nominal_hold"
    PURSUIT_ESCAPE = "pursuit_escape"
    ENCIRCLEMENT = "encirclement"


class CraftRole(str, Enum):
    RED_ATTACKER = "red_attacker"
    BLUE_DEFENDER = "blue_defender"
    BLUE_HVT = "blue_hvt"


class CraftStatus(str, Enum):
    ACTIVE = "active"
    FUEL_DEPLETED = "fuel_depleted"
    CAPTURED = "captured"
    INTERCEPTED = "intercepted"
    ESCAPED = "escaped"
    OUT_OF_BOUNDS = "out_of_bounds"
    FAILED = "failed"


@dataclass(frozen=True)
class CraftConfig:
    craft_id: str
    team: str
    role: CraftRole
    is_hvt: bool
    position: np.ndarray
    velocity: np.ndarray
    fuel: float
    value: float = 1.0
    resource_demand: int = 1
    fail_at_step: Optional[int] = None


@dataclass(frozen=True)
class LimitsConfig:
    max_accel: float
    max_impulse: float
    capture_radius: float
    intercept_radius: float
    escape_radius: float
    max_range: float
    safety_distance: float


@dataclass(frozen=True)
class PeriodicReference:
    period: float
    center: np.ndarray
    x_amplitude: float
    y_amplitude: float
    z_amplitude: float


@dataclass(frozen=True)
class ScenarioSpec:
    schema_version: str
    scenario_id: str
    name: str
    description: str
    seed: int
    behavior: Behavior
    dt: float
    dt_integ: float
    max_steps: Optional[int]
    attackers: Tuple[CraftConfig, ...]
    defenders: Tuple[CraftConfig, ...]
    hvt: CraftConfig
    limits: LimitsConfig
    periodic_reference: Optional[PeriodicReference] = None
    hvts: Tuple[CraftConfig, ...] = ()
    enable_contract_layers: bool = False
    task_layer: Optional[Dict[str, Any]] = None
    decision_layer: Optional[Dict[str, Any]] = None
    scripted_events: Tuple[Dict[str, Any], ...] = ()
    behavior_strategy: Optional[str] = None
    strategy_parameters: Optional[Dict[str, Any]] = None
    blue_defense_mode: str = "legacy_guard"
    blue_target_selection: str = "legacy_round_robin"

    def __post_init__(self) -> None:
        if not self.hvts:
            object.__setattr__(self, "hvts", (self.hvt,))

    @property
    def attacker_count(self) -> int:
        return len(self.attackers)

    @property
    def defender_count(self) -> int:
        return len(self.defenders)

    @property
    def hvt_count(self) -> int:
        return len(self.hvts)

    @property
    def multi_hvt(self) -> bool:
        return len(self.hvts) > 1

    @property
    def scale_label(self) -> str:
        """HVT is deliberately not counted in the right-hand number."""

        return f"{self.attacker_count}v{self.defender_count}"


@dataclass
class CraftState:
    craft_id: str
    team: str
    role: CraftRole
    is_hvt: bool
    position: np.ndarray
    velocity: np.ndarray
    fuel: float
    initial_fuel: float
    status: CraftStatus = CraftStatus.ACTIVE
    value: float = 1.0
    resource_demand: int = 1
    fail_at_step: Optional[int] = None

    def alive(self) -> bool:
        return self.status in (CraftStatus.ACTIVE, CraftStatus.FUEL_DEPLETED)

    def can_thrust(self) -> bool:
        return self.status == CraftStatus.ACTIVE and self.fuel > 0.0


@dataclass(frozen=True)
class SimEvent:
    step: int
    time: float
    event_type: str
    involved: Tuple[str, ...]
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "time": self.time,
            "type": self.event_type,
            "involved": list(self.involved),
            "detail": self.detail,
        }


_TOP_REQUIRED = {
    "schema_version",
    "id",
    "name",
    "seed",
    "dt",
    "dt_integ",
    "max_steps",
    "roles",
    "limits",
}
_TOP_OPTIONAL = {
    "behavior_strategy",
    "strategy_parameters",
    "description",
    "behavior",
    "periodic_reference",
    "enable_contract_layers",
    "task_layer",
    "decision_layer",
    "scripted_events",
    "blue_defense_mode",
    "blue_target_selection",
}
_CRAFT_REQUIRED = {"id", "team", "role", "is_hvt", "position", "velocity", "fuel"}
_CRAFT_OPTIONAL = {
    "value",
    "resource_demand",
    "fail_at_step",
    "hvt_fail_at_step",
    "combat_capability",
    "damage_probability",
}

_LIMIT_FIELDS = {
    "max_accel",
    "max_impulse",
    "capture_radius",
    "intercept_radius",
    "escape_radius",
    "max_range",
    "safety_distance",
}
_PERIODIC_FIELDS = {
    "period",
    "center",
    "x_amplitude",
    "y_amplitude",
    "z_amplitude",
}


def _expect_mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be a JSON object")
    return value


def _strict_keys(
    value: Mapping[str, Any],
    *,
    required: Iterable[str],
    optional: Iterable[str] = (),
    path: str,
) -> None:
    required_set = set(required)
    allowed = required_set | set(optional)
    unknown = sorted(set(value) - allowed)
    missing = sorted(required_set - set(value))
    if unknown:
        raise ValueError(f"{path} contains unknown field(s): {', '.join(unknown)}")
    if missing:
        raise ValueError(f"{path} is missing required field(s): {', '.join(missing)}")


def _finite_float(value: Any, path: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{path} must be a finite number")
    if positive and result <= 0.0:
        raise ValueError(f"{path} must be greater than zero")
    return result


def _integer(value: Any, path: str, *, positive: bool = False, nonnegative: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{path} must be an integer")
    if positive and value <= 0:
        raise ValueError(f"{path} must be greater than zero")
    if nonnegative and value < 0:
        raise ValueError(f"{path} must be non-negative")
    return int(value)


def _vec3(value: Any, path: str) -> np.ndarray:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 3:
        raise ValueError(f"{path} must contain exactly three numbers")
    arr = np.asarray([_finite_float(v, f"{path}[{i}]") for i, v in enumerate(value)], dtype=np.float64)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{path} must be a finite 3-D vector")
    return arr


def _string(value: Any, path: str, *, nonempty: bool = True) -> str:
    if not isinstance(value, str) or (nonempty and not value.strip()):
        raise ValueError(f"{path} must be a non-empty string")
    return value.strip()


def _craft_from_dict(
    value: Any,
    path: str,
    *,
    expected_team: str,
    expected_role: CraftRole,
    expected_hvt: bool,
) -> CraftConfig:
    obj = _expect_mapping(value, path)
    _strict_keys(obj, required=_CRAFT_REQUIRED, optional=_CRAFT_OPTIONAL, path=path)
    craft_id = _string(obj["id"], f"{path}.id")
    team = _string(obj["team"], f"{path}.team")
    role_raw = _string(obj["role"], f"{path}.role")
    is_hvt = obj["is_hvt"]
    if team != expected_team:
        raise ValueError(f"{path}.team must be {expected_team!r}")
    if role_raw != expected_role.value:
        raise ValueError(f"{path}.role must be {expected_role.value!r}")
    if not isinstance(is_hvt, bool) or is_hvt is not expected_hvt:
        raise ValueError(f"{path}.is_hvt must be {expected_hvt}")
    fail_raw = obj.get("fail_at_step", obj.get("hvt_fail_at_step"))
    fail_at_step = None if fail_raw is None else _integer(fail_raw, f"{path}.fail_at_step", positive=True)
    return CraftConfig(
        craft_id=craft_id,
        team=team,
        role=expected_role,
        is_hvt=expected_hvt,
        position=_vec3(obj["position"], f"{path}.position"),
        velocity=_vec3(obj["velocity"], f"{path}.velocity"),
        fuel=_finite_float(obj["fuel"], f"{path}.fuel", positive=True),
        value=_finite_float(obj.get("value", 1.0), f"{path}.value", positive=True),
        resource_demand=_integer(obj.get("resource_demand", 1), f"{path}.resource_demand", positive=True),
        fail_at_step=fail_at_step,
    )


def _parse_roles(
    roles: Mapping[str, Any],
) -> Tuple[Tuple[CraftConfig, ...], Tuple[CraftConfig, ...], Tuple[CraftConfig, ...], bool]:
    """Return attackers, defenders, hvts, and whether the multi-HVT role form was used."""

    has_hvts = "hvts" in roles
    has_hvt = "hvt" in roles
    if not has_hvts and not has_hvt:
        raise ValueError("scenario.roles is missing required field(s): hvt")
    role_required = {"attackers", "defenders"}
    role_optional = set()
    if has_hvts:
        role_required = role_required | {"hvts"}
        role_optional.add("hvt")
    else:
        role_required = role_required | {"hvt"}
    _strict_keys(roles, required=role_required, optional=role_optional, path="scenario.roles")

    attacker_values = roles["attackers"]
    defender_values = roles["defenders"]
    if not isinstance(attacker_values, list):
        raise ValueError("scenario.roles.attackers must be an array")
    if not isinstance(defender_values, list):
        raise ValueError("scenario.roles.defenders must be an array")

    hvt_list_raw = roles["hvts"] if has_hvts else [roles["hvt"]]
    if has_hvts:
        if not isinstance(hvt_list_raw, list) or not hvt_list_raw:
            raise ValueError("scenario.roles.hvts must be a non-empty array")
    using_multi_form = has_hvts
    is_multi_hvt = using_multi_form and isinstance(hvt_list_raw, list) and len(hvt_list_raw) > 1
    if using_multi_form:
        if len(attacker_values) < 1 or len(attacker_values) > 6:
            raise ValueError(
                "scenario.roles.attackers must contain between 1 and 6 red attackers for multi-HVT scenarios"
            )
        if len(defender_values) > 3:
            raise ValueError(
                "scenario.roles.defenders must contain at most 3 blue defenders for multi-HVT scenarios"
            )
    else:
        if len(attacker_values) not in (3, 4):
            raise ValueError("scenario.roles.attackers must contain exactly 3 or 4 red attackers")
        if len(defender_values) not in (2, 3):
            raise ValueError("scenario.roles.defenders must contain exactly 2 or 3 blue defenders")

    attackers = tuple(
        _craft_from_dict(
            item,
            f"scenario.roles.attackers[{idx}]",
            expected_team="red",
            expected_role=CraftRole.RED_ATTACKER,
            expected_hvt=False,
        )
        for idx, item in enumerate(attacker_values)
    )
    defenders = tuple(
        _craft_from_dict(
            item,
            f"scenario.roles.defenders[{idx}]",
            expected_team="blue",
            expected_role=CraftRole.BLUE_DEFENDER,
            expected_hvt=False,
        )
        for idx, item in enumerate(defender_values)
    )

    if has_hvts:
        hvts = tuple(
            _craft_from_dict(
                item,
                f"scenario.roles.hvts[{idx}]",
                expected_team="blue",
                expected_role=CraftRole.BLUE_HVT,
                expected_hvt=True,
            )
            for idx, item in enumerate(roles["hvts"])
        )
        if has_hvt:
            primary = _craft_from_dict(
                roles["hvt"],
                "scenario.roles.hvt",
                expected_team="blue",
                expected_role=CraftRole.BLUE_HVT,
                expected_hvt=True,
            )
            if primary.craft_id != hvts[0].craft_id:
                raise ValueError("scenario.roles.hvt must match scenario.roles.hvts[0] when both are provided")
    else:
        primary = _craft_from_dict(
            roles["hvt"],
            "scenario.roles.hvt",
            expected_team="blue",
            expected_role=CraftRole.BLUE_HVT,
            expected_hvt=True,
        )
        hvts = (primary,)

    return attackers, defenders, hvts, bool(is_multi_hvt)


def scenario_from_dict(data: Mapping[str, Any]) -> ScenarioSpec:
    """Parse and fully validate a scenario object.

    The loader deliberately rejects unknown fields at every schema level so a
    misspelled delivery parameter cannot silently fall back to a default.
    Single-HVT scenarios continue to require ``behavior`` and the classic
    3/4-attacker, 2/3-defender counts.  Multi-HVT scenarios may omit
    ``behavior`` (defaults to confront) and relax those counts.
    """

    obj = _expect_mapping(data, "scenario")
    _strict_keys(obj, required=_TOP_REQUIRED, optional=_TOP_OPTIONAL, path="scenario")

    version = _string(obj["schema_version"], "scenario.schema_version")
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"scenario.schema_version must be one of: {', '.join(sorted(SUPPORTED_SCHEMA_VERSIONS))}"
        )
    scenario_id = _string(obj["id"], "scenario.id")
    blue_defense_mode = _string(obj.get("blue_defense_mode", "legacy_guard"), "scenario.blue_defense_mode")
    if blue_defense_mode not in ("legacy_guard", "formation_guard", "path_block", "predictive_intercept"):
        raise ValueError("unsupported scenario.blue_defense_mode")
    blue_target_selection = _string(obj.get("blue_target_selection", "legacy_round_robin"), "scenario.blue_target_selection")
    if blue_target_selection not in ("legacy_round_robin", "midterm_threat_v1"):
        raise ValueError("unsupported scenario.blue_target_selection")
    name = _string(obj["name"], "scenario.name")
    description = _string(obj.get("description", ""), "scenario.description", nonempty=False)
    seed = _integer(obj["seed"], "scenario.seed")

    roles = _expect_mapping(obj["roles"], "scenario.roles")
    attackers, defenders, hvts, is_multi_hvt = _parse_roles(roles)
    hvt = hvts[0]

    if "behavior" in obj:
        try:
            behavior = Behavior(_string(obj["behavior"], "scenario.behavior"))
        except ValueError as exc:
            supported = ", ".join(v.value for v in Behavior)
            raise ValueError(f"scenario.behavior must be one of: {supported}") from exc
    elif is_multi_hvt or "hvts" in roles:
        behavior = Behavior.CONFRONT
    else:
        raise ValueError("scenario is missing required field(s): behavior")

    dt = _finite_float(obj["dt"], "scenario.dt", positive=True)
    dt_integ = _finite_float(obj["dt_integ"], "scenario.dt_integ", positive=True)
    if dt_integ > dt:
        raise ValueError("scenario.dt_integ must not exceed scenario.dt")
    max_steps = (None if obj["max_steps"] is None
                 else _integer(obj["max_steps"], "scenario.max_steps", positive=True))

    ids = [c.craft_id for c in (*attackers, *defenders, *hvts)]
    if len(ids) != len(set(ids)):
        duplicates = sorted({craft_id for craft_id in ids if ids.count(craft_id) > 1})
        raise ValueError(f"spacecraft ids must be unique; duplicate(s): {', '.join(duplicates)}")

    limits_obj = _expect_mapping(obj["limits"], "scenario.limits")
    _strict_keys(limits_obj, required=_LIMIT_FIELDS, path="scenario.limits")
    limits = LimitsConfig(
        max_accel=_finite_float(limits_obj["max_accel"], "scenario.limits.max_accel", positive=True),
        max_impulse=_finite_float(limits_obj["max_impulse"], "scenario.limits.max_impulse", positive=True),
        capture_radius=_finite_float(limits_obj["capture_radius"], "scenario.limits.capture_radius", positive=True),
        intercept_radius=_finite_float(limits_obj["intercept_radius"], "scenario.limits.intercept_radius", positive=True),
        escape_radius=_finite_float(limits_obj["escape_radius"], "scenario.limits.escape_radius", positive=True),
        max_range=_finite_float(limits_obj["max_range"], "scenario.limits.max_range", positive=True),
        safety_distance=_finite_float(limits_obj["safety_distance"], "scenario.limits.safety_distance", positive=True),
    )
    if limits.escape_radius > limits.max_range:
        raise ValueError("scenario.limits.escape_radius must not exceed max_range")

    periodic: Optional[PeriodicReference] = None
    if behavior is Behavior.ORBIT_HOLD:
        if "periodic_reference" not in obj:
            raise ValueError("orbit_hold requires scenario.periodic_reference")
        periodic_obj = _expect_mapping(obj["periodic_reference"], "scenario.periodic_reference")
        _strict_keys(periodic_obj, required=_PERIODIC_FIELDS, path="scenario.periodic_reference")
        periodic = PeriodicReference(
            period=_finite_float(periodic_obj["period"], "scenario.periodic_reference.period", positive=True),
            center=_vec3(periodic_obj["center"], "scenario.periodic_reference.center"),
            x_amplitude=_finite_float(
                periodic_obj["x_amplitude"], "scenario.periodic_reference.x_amplitude", positive=True
            ),
            y_amplitude=_finite_float(
                periodic_obj["y_amplitude"], "scenario.periodic_reference.y_amplitude", positive=True
            ),
            z_amplitude=_finite_float(
                periodic_obj["z_amplitude"], "scenario.periodic_reference.z_amplitude", positive=True
            ),
        )
        expected = (120.0, 240.0, 80.0, 1200.0)
        actual = (
            periodic.x_amplitude,
            periodic.y_amplitude,
            periodic.z_amplitude,
            periodic.period,
        )
        if not np.allclose(actual, expected, rtol=0.0, atol=1e-9):
            raise ValueError(
                "orbit_hold periodic_reference must use period=1200, "
                "x_amplitude=120, y_amplitude=240, z_amplitude=80"
            )
    elif "periodic_reference" in obj:
        raise ValueError("scenario.periodic_reference is only valid for orbit_hold")

    enable_contract = obj.get("enable_contract_layers")
    if enable_contract is None:
        enable_contract_layers = bool(is_multi_hvt or ("hvts" in roles and len(hvts) > 1))
    elif not isinstance(enable_contract, bool):
        raise ValueError("scenario.enable_contract_layers must be a boolean")
    else:
        enable_contract_layers = enable_contract

    task_layer = None
    if "task_layer" in obj:
        task_layer = dict(_expect_mapping(obj["task_layer"], "scenario.task_layer"))

    decision_layer = None
    if "decision_layer" in obj:
        decision_layer = dict(_expect_mapping(obj["decision_layer"], "scenario.decision_layer"))

    scripted_events: Tuple[Dict[str, Any], ...] = ()
    if "scripted_events" in obj:
        events_raw = obj["scripted_events"]
        if not isinstance(events_raw, list):
            raise ValueError("scenario.scripted_events must be an array")
        from .scripted_events import normalize_scripted_events

        scripted_events = normalize_scripted_events(
            [_expect_mapping(item, f"scenario.scripted_events[{idx}]") for idx, item in enumerate(events_raw)]
        )

    # Fold scripted HVT fail events into craft fail_at_step when provided.
    fail_by_id: Dict[str, int] = {}
    for event in scripted_events:
        et = str(event.get("type", ""))
        if et in ("hvt_fail", "hvt_failed", "despawn_hvt"):
            craft_id = str(event.get("craft_id") or event.get("hvt_id") or "")
            step = event.get("step") or event.get("at_step")
            if craft_id and step is not None:
                fail_by_id[craft_id] = int(step)
    if fail_by_id:
        patched = []
        for craft in hvts:
            step = fail_by_id.get(craft.craft_id, craft.fail_at_step)
            if step != craft.fail_at_step:
                patched.append(
                    CraftConfig(
                        craft_id=craft.craft_id,
                        team=craft.team,
                        role=craft.role,
                        is_hvt=craft.is_hvt,
                        position=craft.position,
                        velocity=craft.velocity,
                        fuel=craft.fuel,
                        value=craft.value,
                        resource_demand=craft.resource_demand,
                        fail_at_step=step,
                    )
                )
            else:
                patched.append(craft)
        hvts = tuple(patched)
        hvt = hvts[0]

    strategy = obj.get("behavior_strategy")
    params = obj.get("strategy_parameters", {})
    if strategy is not None:
        from .strategy_library import create_behavior_strategy
        if not isinstance(strategy, str) or not isinstance(params, dict):
            raise ValueError("behavior_strategy must be a string and strategy_parameters an object")
        create_behavior_strategy(strategy, params)
        if enable_contract_layers:
            raise ValueError("explicit library strategy and contract-layer allocation are separate experiment modes")
    elif params:
        raise ValueError("strategy_parameters requires behavior_strategy")
    return ScenarioSpec(
        schema_version=version,
        scenario_id=scenario_id,
        name=name,
        description=description,
        seed=seed,
        behavior=behavior,
        dt=dt,
        dt_integ=dt_integ,
        max_steps=max_steps,
        attackers=attackers,
        defenders=defenders,
        hvt=hvt,
        limits=limits,
        periodic_reference=periodic,
        hvts=hvts,
        enable_contract_layers=enable_contract_layers,
        task_layer=task_layer,
        decision_layer=decision_layer,
        scripted_events=scripted_events,
        behavior_strategy=strategy,
        strategy_parameters=params,
        blue_defense_mode=blue_defense_mode,
        blue_target_selection=blue_target_selection,
    )


def load_scenario(path: Union[str, Path]) -> ScenarioSpec:
    """Load a UTF-8 JSON file using the strict red-offense schema."""

    scenario_path = Path(path)
    if not scenario_path.is_file():
        raise FileNotFoundError(f"scenario does not exist: {scenario_path}")
    with scenario_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return scenario_from_dict(data)
