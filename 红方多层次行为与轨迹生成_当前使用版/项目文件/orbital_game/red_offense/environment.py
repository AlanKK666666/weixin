"""Independent red-attacker/blue-defender 3-D CW simulation environment."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from ..core.dynamics import CWDynamics
from .types import (
    CraftConfig,
    CraftRole,
    CraftState,
    CraftStatus,
    ScenarioSpec,
    SimEvent,
)


DEFAULT_MU = 3.986004418e14
DEFAULT_REF_A = 7000e3


class RedOffenseEnv:
    """Small-scale environment with semantic roles rather than colour assumptions.

    Execution backends (must match the planner for an honest end-to-end claim):

    * ``cw`` (default): ``step(accelerations)`` integrates ZOH acceleration
      under linear CW. The runner converts planner Δv → ``a = Δv/dt``.
    * ``twobody``: ``step_impulses(delta_v)`` applies an instantaneous Δv then
      coasts under two-body gravity with the matching chief epoch. This is
      **not** interchangeable with ZOH acceleration.

    Declaring ``dynamics_backend="twobody"`` on the action layer while leaving
    this environment on ``cw`` is a mixed path and must not be labelled as
    two-body end-to-end verification.
    """

    def __init__(
        self,
        scenario: ScenarioSpec,
        *,
        execution_backend: str = "cw",
        mean_motion: Optional[float] = None,
        perturbation: object = None,
    ):
        self.scenario = scenario
        self.perturbation = perturbation
        self.execution_backend = str(execution_backend or "cw").lower()
        if self.execution_backend not in {"cw", "twobody"}:
            raise ValueError(
                f"execution_backend must be 'cw' or 'twobody', got {execution_backend!r}"
            )
        self.mean_motion = float(
            mean_motion
            if mean_motion is not None
            else np.sqrt(DEFAULT_MU / DEFAULT_REF_A ** 3)
        )
        self.dynamics = CWDynamics(self.mean_motion)
        self._craft: Dict[str, CraftState] = {}
        self._events: List[SimEvent] = []
        self._history: List[Dict[str, Any]] = []
        self._step = 0
        self._time = 0.0
        self._done = False
        self._outcome: Optional[str] = None
        self._seed = scenario.seed
        self._captured_hvts: List[str] = []
        self._failed_hvts: List[str] = []
        self._last_failed_ids: Tuple[str, ...] = ()

    @property
    def step_count(self) -> int:
        return self._step

    @property
    def time(self) -> float:
        return self._time

    @property
    def outcome(self) -> Optional[str]:
        return self._outcome

    @property
    def captured_hvts(self) -> Tuple[str, ...]:
        return tuple(self._captured_hvts)

    @property
    def failed_hvts(self) -> Tuple[str, ...]:
        return tuple(self._failed_hvts)

    def reset(self, seed: Optional[int] = None) -> Tuple[dict, dict]:
        self._seed = self.scenario.seed if seed is None else int(seed)
        # Seed now guarantees reproducibility and reserves a stable source for
        # future controlled perturbations.  Schema positions themselves are exact.
        np.random.seed(self._seed)
        self._craft = {}
        hvts = self.scenario.hvts if self.scenario.hvts else (self.scenario.hvt,)
        for config in (*self.scenario.attackers, *self.scenario.defenders, *hvts):
            self._craft[config.craft_id] = self._state_from_config(config)
        self._events = []
        self._history = []
        self._step = 0
        self._time = 0.0
        self._done = False
        self._outcome = None
        self._captured_hvts = []
        self._failed_hvts = []
        self._last_failed_ids = ()
        self._record_snapshot()
        return self._build_observation(), {
            "scenario_id": self.scenario.scenario_id,
            "behavior": self.scenario.behavior.value,
            "scale": self.scenario.scale_label,
            "seed": self._seed,
            "attacker_count": len(self.scenario.attackers),
            "defender_count": len(self.scenario.defenders),
            "hvt_count": len(hvts),
            "enable_contract_layers": bool(self.scenario.enable_contract_layers),
            "roles": {
                craft_id: {
                    "team": craft.team,
                    "role": craft.role.value,
                    "is_hvt": craft.is_hvt,
                }
                for craft_id, craft in self._craft.items()
            },
        }

    def step(self, accelerations: Mapping[str, np.ndarray]) -> Tuple[dict, bool, dict]:
        """CW ZOH acceleration step. Raises if ``execution_backend != 'cw'``."""

        if self.execution_backend != "cw":
            raise RuntimeError(
                f"step(accelerations) requires execution_backend='cw', "
                f"got {self.execution_backend!r}; use step_impulses for twobody"
            )
        if self._done:
            raise RuntimeError("episode is complete; call reset before stepping again")
        unknown = sorted(set(accelerations) - set(self._craft))
        if unknown:
            raise ValueError(f"acceleration command contains unknown spacecraft: {', '.join(unknown)}")

        self._step += 1
        self._time = self._step * self.scenario.dt
        applied: Dict[str, np.ndarray] = {}
        self._last_failed_ids = ()

        for craft_id, craft in self._craft.items():
            if not craft.alive():
                applied[craft_id] = np.zeros(3, dtype=np.float64)
                continue
            requested = np.asarray(accelerations.get(craft_id, np.zeros(3)), dtype=np.float64)
            if requested.shape != (3,) or not np.all(np.isfinite(requested)):
                raise ValueError(f"acceleration for {craft_id!r} must be a finite 3-D vector")
            accel = requested.copy()
            accel_cap = min(
                self.scenario.limits.max_accel,
                self.scenario.limits.max_impulse / self.scenario.dt,
            )
            magnitude = float(np.linalg.norm(accel))
            if magnitude > accel_cap:
                accel *= accel_cap / magnitude
            if not craft.can_thrust():
                accel[:] = 0.0
            else:
                delta_v_cost = float(np.linalg.norm(accel)) * self.scenario.dt
                if delta_v_cost > craft.fuel:
                    accel *= craft.fuel / max(delta_v_cost, 1e-12)
                    delta_v_cost = craft.fuel
                craft.fuel = max(0.0, craft.fuel - delta_v_cost)

            state = np.concatenate((craft.position, craft.velocity))
            propagated = self.dynamics.propagate(
                state,
                accel,
                self.scenario.dt,
                self.scenario.dt_integ,
            )
            if propagated.shape != (6,) or not np.all(np.isfinite(propagated)):
                raise RuntimeError(f"non-finite CW state generated for {craft_id}")
            craft.position = propagated[:3].copy()
            craft.velocity = propagated[3:].copy()
            applied[craft_id] = accel.copy()

        return self._finish_step(applied_acceleration=applied, applied_impulse=None)

    def step_impulses(self, impulses: Mapping[str, np.ndarray]) -> Tuple[dict, bool, dict]:
        """Two-body impulsive Δv + coast. Raises if ``execution_backend != 'twobody'``."""

        if self.execution_backend != "twobody":
            raise RuntimeError(
                f"step_impulses requires execution_backend='twobody', "
                f"got {self.execution_backend!r}; use step(accelerations) for cw"
            )
        if self._done:
            raise RuntimeError("episode is complete; call reset before stepping again")
        unknown = sorted(set(impulses) - set(self._craft))
        if unknown:
            raise ValueError(f"impulse command contains unknown spacecraft: {', '.join(unknown)}")

        from orbital_game.dynamics.twobody import step_relative_twobody

        if str(getattr(self.perturbation,"model","none")) == "multisource":
            from ..dynamics.celestial import TableEphemeris
            ephemeris = TableEphemeris(self.perturbation.ephemeris)
            epoch = self.perturbation.epoch_seconds + self._time
            ephemeris.state("sun",epoch)
            ephemeris.state("sun",epoch+self.scenario.dt)
        self._step += 1
        self._time = self._step * self.scenario.dt
        applied_dv: Dict[str, np.ndarray] = {}
        # Accel equivalent for audit only: a = dv/dt (not what the propagator used).
        applied_accel: Dict[str, np.ndarray] = {}
        self._last_failed_ids = ()
        # step_index = completed step index after increment = self._step - 1
        step_index = self._step - 1

        for craft_id, craft in self._craft.items():
            if not craft.alive():
                applied_dv[craft_id] = np.zeros(3, dtype=np.float64)
                applied_accel[craft_id] = np.zeros(3, dtype=np.float64)
                continue
            requested = np.asarray(impulses.get(craft_id, np.zeros(3)), dtype=np.float64)
            if requested.shape != (3,) or not np.all(np.isfinite(requested)):
                raise ValueError(f"impulse for {craft_id!r} must be a finite 3-D vector")
            dv = requested.copy()
            impulse_cap = float(self.scenario.limits.max_impulse)
            magnitude = float(np.linalg.norm(dv))
            if magnitude > impulse_cap:
                dv *= impulse_cap / magnitude
            if not craft.can_thrust():
                dv[:] = 0.0
            else:
                delta_v_cost = float(np.linalg.norm(dv))
                if delta_v_cost > craft.fuel:
                    dv *= craft.fuel / max(delta_v_cost, 1e-12)
                    delta_v_cost = craft.fuel
                craft.fuel = max(0.0, craft.fuel - delta_v_cost)

            state = np.concatenate((craft.position, craft.velocity))
            propagated = step_relative_twobody(
                state,
                dv,
                dt=float(self.scenario.dt),
                n_mean=float(self.mean_motion),
                step_index=int(step_index),
                perturbation=self.perturbation,
            )
            if propagated.shape != (6,) or not np.all(np.isfinite(propagated)):
                raise RuntimeError(f"non-finite twobody state generated for {craft_id}")
            craft.position = propagated[:3].copy()
            craft.velocity = propagated[3:].copy()
            applied_dv[craft_id] = dv.copy()
            applied_accel[craft_id] = dv / max(float(self.scenario.dt), 1e-12)

        return self._finish_step(applied_acceleration=applied_accel, applied_impulse=applied_dv)

    def _finish_step(
        self,
        *,
        applied_acceleration: Mapping[str, np.ndarray],
        applied_impulse: Optional[Mapping[str, np.ndarray]],
    ) -> Tuple[dict, bool, dict]:
        step_events: List[SimEvent] = []
        for craft in self._craft.values():
            if craft.status is CraftStatus.ACTIVE and craft.fuel <= 1e-12:
                craft.status = CraftStatus.FUEL_DEPLETED
                step_events.append(
                    SimEvent(
                        self._step,
                        self._time,
                        "fuel_depleted",
                        (craft.craft_id,),
                        f"{craft.craft_id} exhausted its delta-v budget and now drifts",
                    )
                )

        # Boundary semantics are evaluated before proximity events.  In
        # particular, an HVT crossing the escape boundary is never rewritten as
        # a capture merely because another craft is also outside the arena.
        step_events.extend(self._detect_boundaries())
        step_events.extend(self._apply_scripted_hvt_failures())
        step_events.extend(self._apply_scripted_hvt_dynamics())
        if any(hvt.alive() for hvt in self._hvts()):
            step_events.extend(self._detect_interceptions())
            step_events.extend(self._detect_hvt_capture())

        failed_ids = tuple(
            sorted(
                {
                    craft_id
                    for event in step_events
                    if event.event_type in ("hvt_failed", "hvt_captured", "hvt_escaped")
                    for craft_id in event.involved
                    if craft_id in {h.craft_id for h in self._hvts()}
                }
            )
        )
        self._last_failed_ids = failed_ids

        self._events.extend(step_events)
        self._outcome = self._termination_outcome()
        self._done = self._outcome is not None
        self._record_snapshot()
        obs = self._build_observation()
        info = {
            "events_this_step": [event.to_dict() for event in step_events],
            "outcome": self._outcome,
            "termination_reason": self._outcome,
            "applied_acceleration": {
                key: np.asarray(value, dtype=np.float64).copy()
                for key, value in applied_acceleration.items()
            },
            "applied_impulse": (
                {
                    key: np.asarray(value, dtype=np.float64).copy()
                    for key, value in applied_impulse.items()
                }
                if applied_impulse is not None
                else None
            ),
            "execution_backend": self.execution_backend,
            "control_semantics": (
                "impulse_dv" if self.execution_backend == "twobody" else "zoh_accel"
            ),
            "active_count": self._active_counts(),
            "step": self._step,
            "time": self._time,
            "hvt_failed_ids": failed_ids,
            "captured_hvts": list(self._captured_hvts),
            "failed_hvts": list(self._failed_hvts),
        }
        return obs, self._done, info

    def get_history(self) -> List[Dict[str, Any]]:
        return list(self._history)

    def get_all_events(self) -> List[dict]:
        return [event.to_dict() for event in self._events]

    def get_spacecraft(self, craft_id: str) -> CraftState:
        return self._craft[craft_id]

    @staticmethod
    def _state_from_config(config: CraftConfig) -> CraftState:
        return CraftState(
            craft_id=config.craft_id,
            team=config.team,
            role=config.role,
            is_hvt=config.is_hvt,
            position=config.position.copy(),
            velocity=config.velocity.copy(),
            fuel=float(config.fuel),
            initial_fuel=float(config.fuel),
            value=float(config.value),
            resource_demand=int(config.resource_demand),
            fail_at_step=config.fail_at_step,
        )

    def _attackers(self) -> List[CraftState]:
        return [craft for craft in self._craft.values() if craft.role is CraftRole.RED_ATTACKER]

    def _defenders(self) -> List[CraftState]:
        return [craft for craft in self._craft.values() if craft.role is CraftRole.BLUE_DEFENDER]

    def _hvts(self) -> List[CraftState]:
        return [craft for craft in self._craft.values() if craft.role is CraftRole.BLUE_HVT]

    def _hvt(self) -> CraftState:
        """Primary HVT (first configured / still preferred for single-HVT paths)."""

        primary_id = self.scenario.hvt.craft_id
        if primary_id in self._craft:
            return self._craft[primary_id]
        return self._hvts()[0]

    def _apply_scripted_hvt_failures(self) -> List[SimEvent]:
        events: List[SimEvent] = []
        for hvt in self._hvts():
            if not hvt.alive():
                continue
            if hvt.fail_at_step is not None and self._step >= int(hvt.fail_at_step):
                hvt.status = CraftStatus.FAILED
                if hvt.craft_id not in self._failed_hvts:
                    self._failed_hvts.append(hvt.craft_id)
                events.append(
                    SimEvent(
                        self._step,
                        self._time,
                        "hvt_failed",
                        (hvt.craft_id,),
                        f"scripted failure / despawn of HVT {hvt.craft_id} at step {self._step}",
                    )
                )
        return events

    def _apply_scripted_hvt_dynamics(self) -> List[SimEvent]:
        """Apply mid-episode HVT spawn / relocate / value-change scripted events."""

        from .scripted_events import events_at_step, event_type_of

        events: List[SimEvent] = []
        now = events_at_step(self.scenario.scripted_events, int(self._step))
        for raw in now:
            et = event_type_of(raw)
            if et in ("hvt_fail", "hvt_failed", "despawn_hvt"):
                cid = str(raw.get("craft_id") or raw.get("hvt_id") or "").strip()
                hvt = self._craft.get(cid)
                if hvt is not None and hvt.is_hvt and hvt.alive():
                    hvt.status = CraftStatus.FAILED
                    if cid not in self._failed_hvts:
                        self._failed_hvts.append(cid)
                    events.append(SimEvent(self._step,self._time,"hvt_failed",(cid,),
                        str(raw.get("detail") or "scripted HVT failure")))
                continue
            if et in ("hvt_spawn", "spawn_hvt", "hvt_add"):
                craft_id = str(raw.get("craft_id") or raw.get("hvt_id") or "").strip()
                if not craft_id:
                    continue
                if craft_id in self._craft and self._craft[craft_id].alive():
                    continue
                pos = np.asarray(raw.get("position", [0.0, -800.0, 0.0]), dtype=np.float64).reshape(3)
                vel = np.asarray(raw.get("velocity", [0.0, 0.25, 0.0]), dtype=np.float64).reshape(3)
                fuel = float(raw.get("fuel", 50.0))
                value = float(raw.get("value", 1.0))
                demand = int(raw.get("resource_demand", 1))
                self._craft[craft_id] = CraftState(
                    craft_id=craft_id,
                    team="blue",
                    role=CraftRole.BLUE_HVT,
                    is_hvt=True,
                    position=pos.copy(),
                    velocity=vel.copy(),
                    fuel=fuel,
                    initial_fuel=fuel,
                    value=value,
                    resource_demand=demand,
                )
                events.append(
                    SimEvent(
                        self._step,
                        self._time,
                        "hvt_spawned",
                        (craft_id,),
                        str(raw.get("detail") or f"scripted spawn of HVT {craft_id} at step {self._step}"),
                    )
                )
            elif et in ("hvt_maneuver", "hvt_relocate", "hvt_move"):
                craft_id = str(raw.get("craft_id") or raw.get("hvt_id") or "").strip()
                if craft_id not in self._craft:
                    continue
                hvt = self._craft[craft_id]
                if not hvt.is_hvt or not hvt.alive():
                    continue
                if "position" in raw:
                    hvt.position = np.asarray(raw["position"], dtype=np.float64).reshape(3).copy()
                if "velocity" in raw:
                    hvt.velocity = np.asarray(raw["velocity"], dtype=np.float64).reshape(3).copy()
                if "delta_position" in raw:
                    hvt.position = hvt.position + np.asarray(raw["delta_position"], dtype=np.float64).reshape(3)
                if "delta_velocity" in raw:
                    hvt.velocity = hvt.velocity + np.asarray(raw["delta_velocity"], dtype=np.float64).reshape(3)
                events.append(
                    SimEvent(
                        self._step,
                        self._time,
                        "hvt_maneuvered",
                        (craft_id,),
                        str(raw.get("detail") or f"scripted relocate/maneuver of HVT {craft_id} at step {self._step}"),
                    )
                )
            elif et == "hvt_value_change":
                craft_id = str(raw.get("craft_id") or raw.get("hvt_id") or "").strip()
                if craft_id not in self._craft:
                    continue
                hvt = self._craft[craft_id]
                if not hvt.is_hvt or not hvt.alive():
                    continue
                if "value" in raw:
                    hvt.value = float(raw["value"])
                events.append(
                    SimEvent(
                        self._step,
                        self._time,
                        "hvt_value_changed",
                        (craft_id,),
                        str(raw.get("detail") or f"scripted value change of HVT {craft_id} to {hvt.value}"),
                    )
                )
        return events

    def _detect_boundaries(self) -> List[SimEvent]:
        events: List[SimEvent] = []
        for hvt in self._hvts():
            if hvt.alive() and float(np.linalg.norm(hvt.position)) >= self.scenario.limits.escape_radius:
                hvt.status = CraftStatus.ESCAPED
                events.append(
                    SimEvent(
                        self._step,
                        self._time,
                        "hvt_escaped",
                        (hvt.craft_id,),
                        "blue HVT crossed the configured escape radius",
                    )
                )
        for craft in self._craft.values():
            if craft.is_hvt or not craft.alive():
                continue
            if float(np.linalg.norm(craft.position)) >= self.scenario.limits.max_range:
                craft.status = CraftStatus.OUT_OF_BOUNDS
                events.append(
                    SimEvent(
                        self._step,
                        self._time,
                        "out_of_bounds",
                        (craft.craft_id,),
                        f"{craft.craft_id} crossed the simulation range",
                    )
                )
        return events

    def _detect_interceptions(self) -> List[SimEvent]:
        events: List[SimEvent] = []
        active_defenders = [craft for craft in self._defenders() if craft.alive()]
        for attacker in self._attackers():
            if not attacker.alive():
                continue
            closest: Optional[CraftState] = None
            closest_distance = float("inf")
            for defender in active_defenders:
                distance = float(np.linalg.norm(attacker.position - defender.position))
                if distance < closest_distance:
                    closest = defender
                    closest_distance = distance
            if closest is not None and closest_distance <= self.scenario.limits.intercept_radius:
                attacker.status = CraftStatus.INTERCEPTED
                events.append(
                    SimEvent(
                        self._step,
                        self._time,
                        "attacker_intercepted",
                        (closest.craft_id, attacker.craft_id),
                        f"blue defender intercepted red attacker at {closest_distance:.3f} m",
                    )
                )
        return events

    def _detect_hvt_capture(self) -> List[SimEvent]:
        events: List[SimEvent] = []
        active_attackers = [attacker for attacker in self._attackers() if attacker.alive()]
        for hvt in self._hvts():
            if not hvt.alive():
                continue
            if self.scenario.behavior.value == "encirclement" and len(self._hvts()) == 1:
                # Contract/scenario limits only define capture_radius. Angular
                # spread (gap≤160°) ensures the ring is not collapsed onto one
                # side before a capture counts. The former extra requirement
                # max(distances)≤1.30·capture_radius is NOT in scenario JSON and
                # blocked capture after formed rings (min≈40m, others still on
                # the formation ring ≫ capture_radius) — removed 2026-09-15.
                if len(active_attackers) < 3:
                    continue
                offsets = [attacker.position - hvt.position for attacker in active_attackers]
                distances = [float(np.linalg.norm(offset)) for offset in offsets]
                angles = np.sort(
                    np.mod(
                        np.asarray([np.arctan2(offset[1], offset[0]) for offset in offsets]),
                        2.0 * np.pi,
                    )
                )
                gaps = np.diff(np.concatenate((angles, [angles[0] + 2.0 * np.pi])))
                if (
                    float(np.degrees(np.max(gaps))) > 160.0
                    or min(distances) > self.scenario.limits.capture_radius
                ):
                    continue
            candidates = []
            for attacker in active_attackers:
                distance = float(np.linalg.norm(attacker.position - hvt.position))
                if distance <= self.scenario.limits.capture_radius:
                    candidates.append((distance, attacker))
            if not candidates:
                continue
            distance, attacker = min(candidates, key=lambda item: (item[0], item[1].craft_id))
            hvt.status = CraftStatus.CAPTURED
            if hvt.craft_id not in self._captured_hvts:
                self._captured_hvts.append(hvt.craft_id)
            events.append(
                SimEvent(
                    self._step,
                    self._time,
                    "hvt_captured",
                    (attacker.craft_id, hvt.craft_id),
                    f"red attacker captured blue HVT at {distance:.3f} m",
                )
            )
        return events

    def _termination_outcome(self) -> Optional[str]:
        hvts = self._hvts()
        alive_hvts = [hvt for hvt in hvts if hvt.alive()]
        if len(hvts) == 1:
            hvt = hvts[0]
            if hvt.status is CraftStatus.ESCAPED:
                return "hvt_escaped"
            if hvt.status is CraftStatus.CAPTURED:
                return "hvt_captured"
            if hvt.status is CraftStatus.FAILED:
                return "hvt_failed"
        else:
            # A captured subset is not a successful whole-target mission.
            if not alive_hvts:
                if all(hvt.status is CraftStatus.CAPTURED for hvt in hvts):
                    return "hvt_captured"
                if self._captured_hvts:
                    return "partial_hvt_capture"
                if any(hvt.status is CraftStatus.ESCAPED for hvt in hvts):
                    return "hvt_escaped"
                if self._failed_hvts:
                    return "hvt_failed"
                return "hvt_resolved"
        if not any(attacker.alive() for attacker in self._attackers()):
            # Elimination is the terminal condition; the event/status trace
            # separately records whether each loss was an interception or an
            # out-of-bounds failure.
            return "all_attackers_eliminated"
        if self.scenario.max_steps is not None and self._step >= self.scenario.max_steps:
            return "timeout"
        return None

    def _active_counts(self) -> Dict[str, int]:
        return {
            "red_attackers": sum(craft.alive() for craft in self._attackers()),
            "blue_defenders": sum(craft.alive() for craft in self._defenders()),
            "blue_hvt": sum(craft.alive() for craft in self._hvts()),
        }

    def _build_observation(self) -> dict:
        obs: Dict[str, Any] = {
            "red": {},
            "blue": {},
            "step": self._step,
            "time": self._time,
            "behavior": self.scenario.behavior.value,
        }
        for craft_id, craft in self._craft.items():
            entry = {
                "team": craft.team,
                "role": craft.role.value,
                "is_hvt": craft.is_hvt,
                "pos": craft.position.copy(),
                "vel": craft.velocity.copy(),
                "fuel": float(craft.fuel),
                "status": craft.status.value,
                "value": float(craft.value),
                "resource_demand": int(craft.resource_demand),
            }
            obs[craft.team][craft_id] = entry
        red_ids = sorted(obs["red"])
        blue_ids = sorted(obs["blue"])
        obs["red_ids"] = red_ids
        obs["blue_ids"] = blue_ids
        obs["red_distance_matrix"] = self._distance_matrix(red_ids, red_ids)
        obs["blue_distance_matrix"] = self._distance_matrix(blue_ids, blue_ids)
        obs["cross_distance_matrix"] = self._distance_matrix(red_ids, blue_ids)
        obs["hvt_id"] = self._hvt().craft_id
        obs["hvt_ids"] = [craft.craft_id for craft in self._hvts()]
        obs["hvt_failed_ids"] = list(self._last_failed_ids)
        obs["captured_hvts"] = list(self._captured_hvts)
        return obs

    def _distance_matrix(self, row_ids: List[str], column_ids: List[str]) -> np.ndarray:
        matrix = np.zeros((len(row_ids), len(column_ids)), dtype=np.float64)
        for row, row_id in enumerate(row_ids):
            for column, column_id in enumerate(column_ids):
                matrix[row, column] = np.linalg.norm(
                    self._craft[row_id].position - self._craft[column_id].position
                )
        return matrix

    def _record_snapshot(self) -> None:
        snapshot: Dict[str, Any] = {
            "step": self._step,
            "time": self._time,
            "spacecraft": {},
        }
        for craft_id, craft in self._craft.items():
            snapshot["spacecraft"][craft_id] = {
                "team": craft.team,
                "role": craft.role.value,
                "is_hvt": craft.is_hvt,
                "pos": craft.position.copy(),
                "vel": craft.velocity.copy(),
                "fuel": float(craft.fuel),
                "status": craft.status.value,
                "value": float(craft.value),
                "resource_demand": int(craft.resource_demand),
            }
        self._history.append(snapshot)
