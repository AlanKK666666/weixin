"""Rule-based red offense and blue opposition policies in full 3-D LVLH."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional, Tuple, Union

import numpy as np

from ..core.dynamics import CWDynamics
from ..decision_layer import (
    AgentSnapshot,
    DecisionLayerConfig,
    DecisionLayerManager,
    TargetSnapshot,
)
from ..task_layer import (
    AgentSpec,
    CommConfig,
    HVTSpec,
    TaskLayerConfig,
    TaskLayerManager,
)
from .interface import (
    CraftView,
    RedOffensePolicy,
    RedPolicyInput,
    RedPolicyOutput,
    ReferenceState,
    clip_delta_v,
)
from .scripted_events import CommRuntimeState, events_at_step, event_type_of
from .types import Behavior, PeriodicReference, ScenarioSpec


def _constant_control_intercept(
    attacker: CraftView,
    target_forecast: np.ndarray,
    *,
    mean_motion: float,
    dt: float,
    max_impulse: float,
    capture_radius: float,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """First pulse of a causal CW receding-horizon cut-off controller.

    Each candidate assumes one bounded impulse repeated over its horizon and
    minimizes terminal position error to the known-rule target rollout.  The
    assumption is rebuilt after every observation and is reported explicitly;
    it is a behavior command, not an optimality certificate.
    """

    forecast = np.asarray(target_forecast, dtype=np.float64)
    if forecast.ndim != 2 or forecast.shape[1] != 6 or len(forecast) < 3:
        raise ValueError("target forecast must contain at least three six-states")
    dynamics = CWDynamics(float(mean_motion))
    A, B_accel = dynamics.discrete_matrices(float(dt), min(float(dt), 1.0))
    B = B_accel / float(dt)
    x0 = np.r_[attacker.position, attacker.velocity]
    cap = min(float(max_impulse), max(float(attacker.fuel), 0.0))
    best = None
    candidates = sorted(
        set(min(len(forecast) - 1, h) for h in (3, 6, 9, 12, 18, 24, 30, 36, 48, 60))
    )
    for horizon in candidates:
        phi = np.linalg.matrix_power(A, horizon)
        gain = sum(
            (np.linalg.matrix_power(A, j) @ B for j in range(horizon)),
            start=np.zeros_like(B),
        )
        raw, *_ = np.linalg.lstsq(gain[:3], forecast[horizon, :3] - (phi @ x0)[:3], rcond=None)
        raw_norm = float(np.linalg.norm(raw))
        command = raw if raw_norm <= cap else raw * (cap / max(raw_norm, 1.0e-15))
        terminal = phi @ x0 + gain @ command
        miss = float(np.linalg.norm(terminal[:3] - forecast[horizon, :3]))
        # Once a candidate reaches the physical capture ball, prefer the
        # earliest such horizon instead of wasting time on exact rendezvous.
        score = max(0.0, miss - float(capture_radius)) + 0.02 * horizon * float(dt)
        row = (score, horizon, command, miss, raw_norm)
        if best is None or row[0] < best[0]:
            best = row
    assert best is not None
    return best[2].copy(), {
        "horizon_steps": float(best[1]),
        "predicted_terminal_miss_m": float(best[3]),
        "unconstrained_constant_impulse_mps": float(best[4]),
    }


def primary_intent_for_behavior(behavior: Behavior) -> str:
    """Scenario-primary discrete intent (contract B mapping)."""

    if behavior is Behavior.CONFRONT:
        return "intercept"
    if behavior in (Behavior.ORBIT_HOLD, Behavior.NOMINAL_HOLD):
        return "intercept"
    if behavior is Behavior.PURSUIT_ESCAPE:
        return "pursuit"
    if behavior is Behavior.ENCIRCLEMENT:
        return "encirclement"
    return "pursuit"


def select_intents_with_primary(
    *,
    primary: str,
    agent_snaps: Mapping[str, AgentSnapshot],
    target_snaps: Mapping[str, TargetSnapshot],
    assignments: Mapping[str, str],
    config: DecisionLayerConfig,
    critical_margin: float = 0.55,
) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]]]:
    """Hold scenario-primary intent; allow rare critical overrides only.

    Overrides require (1) score margin and (2) a regime gate that justifies
    leaving the mission primary (not merely mid-range scoring preference).
    """

    from ..decision_layer.differential import relative_range_closure
    from ..decision_layer.intent_engine import critical_state_scores

    forced: Dict[str, str] = {}
    reasons: Dict[str, Dict[str, Any]] = {}
    r_int = float(max(config.intercept_dist_m, 1.0))
    r_enc = float(max(config.encircle_dist_m, r_int + 1.0))
    for aid, agent in agent_snaps.items():
        tid = assignments.get(aid)
        target = target_snaps.get(tid) if tid is not None else None
        if target is None or not target.alive:
            forced[aid] = primary
            reasons[aid] = {"mode": "primary_default", "primary": primary, "reason": "no_alive_target"}
            continue
        scores = critical_state_scores(agent, target, config=config)
        primary_score = float(scores.get(primary, -1e9))  # type: ignore[arg-type]
        best_intent = max(scores.items(), key=lambda kv: (kv[1], kv[0]))[0]
        best_score = float(scores[best_intent])
        dist, closure = relative_range_closure(agent.state, target.state)
        allow = False
        gate = ""
        if best_intent != primary and best_score > primary_score + float(critical_margin):
            if primary == "intercept" and best_intent == "pursuit" and dist > r_enc:
                allow, gate = True, "target_fled_beyond_encircle"
            elif primary == "pursuit" and best_intent == "intercept" and dist < 0.55 * r_int and closure > 0.05:
                allow, gate = True, "closing_inside_intercept_gate"
            elif primary == "encirclement" and best_intent == "intercept" and dist < 0.75 * float(
                config.capture_radius_m
            ):
                allow, gate = True, "terminal_capture_inside_ring"
        if allow:
            forced[aid] = str(best_intent)
            reasons[aid] = {
                "mode": "critical_override",
                "primary": primary,
                "chosen": str(best_intent),
                "gate": gate,
                "range_m": float(dist),
                "closure_mps": float(closure),
                "primary_score": primary_score,
                "chosen_score": best_score,
                "margin": float(critical_margin),
                "scores": {k: float(v) for k, v in scores.items()},
            }
        else:
            forced[aid] = primary
            reasons[aid] = {
                "mode": "primary_hold",
                "primary": primary,
                "best_alt": str(best_intent),
                "blocked_override": bool(best_intent != primary),
                "range_m": float(dist),
                "closure_mps": float(closure),
                "primary_score": primary_score,
                "best_score": best_score,
                "score_advantage": float(best_score - primary_score),
                "margin": float(critical_margin),
                "scores": {k: float(v) for k, v in scores.items()},
            }
    return forced, reasons


def periodic_reference_state(reference: PeriodicReference, time_s: float) -> dict:
    """Return the required 3-D periodic HVT reference and analytic derivatives.

    x = cx + 120 cos(theta)
    y = cy - 240 sin(theta)
    z = cz + 80 cos(theta), theta = 2*pi*t/1200
    """

    omega = 2.0 * np.pi / reference.period
    phase = float(omega * float(time_s))
    cosine = np.cos(phase)
    sine = np.sin(phase)
    position = reference.center + np.array(
        [
            reference.x_amplitude * cosine,
            -reference.y_amplitude * sine,
            reference.z_amplitude * cosine,
        ],
        dtype=np.float64,
    )
    velocity = np.array(
        [
            -reference.x_amplitude * omega * sine,
            -reference.y_amplitude * omega * cosine,
            -reference.z_amplitude * omega * sine,
        ],
        dtype=np.float64,
    )
    acceleration = np.array(
        [
            -reference.x_amplitude * omega * omega * cosine,
            reference.y_amplitude * omega * omega * sine,
            -reference.z_amplitude * omega * omega * cosine,
        ],
        dtype=np.float64,
    )
    return {
        "position": position,
        "velocity": velocity,
        "acceleration": acceleration,
        "phase": float(np.mod(phase, 2.0 * np.pi)),
    }


def _natural_cw_acceleration(position: np.ndarray, velocity: np.ndarray, n: float) -> np.ndarray:
    x, _, z = np.asarray(position, dtype=np.float64)
    vx, vy, _ = np.asarray(velocity, dtype=np.float64)
    return np.array(
        [2.0 * n * vy + 3.0 * n * n * x, -2.0 * n * vx, -n * n * z],
        dtype=np.float64,
    )


def _tracking_delta_v(
    craft: CraftView,
    reference_position: np.ndarray,
    reference_velocity: np.ndarray,
    reference_acceleration: np.ndarray,
    *,
    n: float,
    dt: float,
    max_impulse: float,
    kp: float,
    kd: float,
    extra_acceleration: Optional[np.ndarray] = None,
) -> np.ndarray:
    """CW feed-forward plus Cartesian PD, returned as an impulse."""

    ref_pos = np.asarray(reference_position, dtype=np.float64).reshape(3)
    ref_vel = np.asarray(reference_velocity, dtype=np.float64).reshape(3)
    ref_accel = np.asarray(reference_acceleration, dtype=np.float64).reshape(3)
    feed_forward = ref_accel - _natural_cw_acceleration(ref_pos, ref_vel, n)
    feedback = kp * (ref_pos - craft.position) + kd * (ref_vel - craft.velocity)
    accel = feed_forward + feedback
    if extra_acceleration is not None:
        accel = accel + np.asarray(extra_acceleration, dtype=np.float64).reshape(3)
    return clip_delta_v(accel * dt, craft.fuel, max_impulse)


def _unit(vector: np.ndarray, fallback: Optional[np.ndarray] = None) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64).reshape(3)
    magnitude = float(np.linalg.norm(vector))
    if magnitude > 1e-9:
        return vector / magnitude
    if fallback is None:
        return np.zeros(3, dtype=np.float64)
    return np.asarray(fallback, dtype=np.float64).reshape(3)


def _attacker_repulsion(
    craft: CraftView,
    attackers: Iterable[CraftView],
    safety_distance: float,
) -> np.ndarray:
    """Harder same-team separation: activate earlier and scale with closing speed."""

    repulsion = np.zeros(3, dtype=np.float64)
    activation = max(2.8 * safety_distance, 1.0)
    for other in attackers:
        if other.craft_id == craft.craft_id or not other.alive:
            continue
        delta = craft.position - other.position
        distance = float(np.linalg.norm(delta))
        if distance < activation:
            if distance <= 1e-9:
                sign = -1.0 if craft.craft_id < other.craft_id else 1.0
                direction = np.array([sign, 0.0, 0.5 * sign], dtype=np.float64)
                direction = _unit(direction)
            else:
                direction = delta / distance
            radial_rate = float(np.dot(direction, craft.velocity - other.velocity))
            closing_speed = max(0.0, -radial_rate)
            # Stronger potential near the hard safety boundary.
            proximity = (activation - distance) / max(activation, 1.0)
            repulsion += direction * (
                proximity * proximity * 4.0e-4 + closing_speed * 3.0e-2 + proximity * 8.0e-5
            )
    return repulsion


def _resolve_hvts(inp: RedPolicyInput) -> Dict[str, CraftView]:
    if inp.hvts:
        return dict(inp.hvts)
    return {inp.hvt.craft_id: inp.hvt}


def _resolve_target(inp: RedPolicyInput, target_id: Optional[str] = None) -> CraftView:
    hvts = _resolve_hvts(inp)
    if target_id and target_id in hvts:
        return hvts[target_id]
    alive = [craft for craft in hvts.values() if craft.alive]
    if alive:
        return sorted(alive, key=lambda craft: craft.craft_id)[0]
    return inp.hvt


class _BaseRedPolicy:
    name = "base"
    label = "red_attack"
    lead_time = 25.0
    kp = 1.6e-5
    kd = 8.0e-3

    def compute(self, inp: RedPolicyInput) -> RedPolicyOutput:
        actions: Dict[str, np.ndarray] = {}
        assignments: Dict[str, str] = {}
        labels: Dict[str, str] = {}
        meta: Dict[str, dict] = {}
        references: Dict[str, ReferenceState] = {}
        active_attackers = [craft for craft in inp.attackers.values() if craft.alive]
        ordered_ids = sorted(inp.attackers)
        primary = _resolve_target(inp)
        for craft_id in ordered_ids:
            attacker = inp.attackers[craft_id]
            if not attacker.alive:
                continue
            index = ordered_ids.index(craft_id)
            reference_position, reference_velocity, reference_acceleration, extra = self._reference(
                attacker, index, len(ordered_ids), inp, target=primary
            )
            extra += _attacker_repulsion(attacker, active_attackers, inp.safety_distance)
            actions[craft_id] = _tracking_delta_v(
                attacker,
                reference_position,
                reference_velocity,
                reference_acceleration,
                n=inp.mean_motion,
                dt=inp.dt,
                max_impulse=inp.max_impulse,
                kp=self.kp,
                kd=self.kd,
                extra_acceleration=extra,
            )
            assignments[craft_id] = primary.craft_id
            labels[craft_id] = self.label
            details = self._reference_details(index, len(ordered_ids), inp)
            phase = (
                None
                if not inp.periodic_reference or inp.periodic_reference.get("phase") is None
                else float(inp.periodic_reference["phase"])
            )
            meta[craft_id] = {
                "target_id": primary.craft_id,
                "behavior": self.label,
                "reference_position": reference_position.copy(),
                "reference_velocity": reference_velocity.copy(),
                "reference_acceleration": reference_acceleration.copy(),
                "phase": phase,
                **details,
            }
            references[craft_id] = ReferenceState(
                target_id=primary.craft_id,
                intent=self.label,
                position=reference_position.copy(),
                velocity=reference_velocity.copy(),
                acceleration=reference_acceleration.copy(),
                phase=phase,
                metadata=dict(details),
            )
        return RedPolicyOutput(
            actions_dv=actions,
            assignments=assignments,
            behavior_labels=labels,
            meta=meta,
            reference_states=references,
        )

    def _reference(
        self,
        attacker: CraftView,
        index: int,
        team_size: int,
        inp: RedPolicyInput,
        target: Optional[CraftView] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        raise NotImplementedError

    def _reference_details(
        self,
        index: int,
        team_size: int,
        inp: RedPolicyInput,
    ) -> Dict[str, object]:
        return {}

    @staticmethod
    def _slot_offset(index: int, capture_radius: float, safety_distance: float) -> np.ndarray:
        if index == 0:
            return np.zeros(3, dtype=np.float64)
        # Keep one capture-axis attacker and two genuinely separated flankers.
        # Offsets smaller than the safety radius made the three references
        # geometrically incompatible with the declared separation constraint.
        magnitude = 1.15 * safety_distance
        sign = -1.0 if index % 2 else 1.0
        return np.array([sign * magnitude, 0.0, -sign * 0.55 * magnitude], dtype=np.float64)


class ConfrontRedPolicy(_BaseRedPolicy):
    name = Behavior.CONFRONT.value
    label = "confront_attack"
    lead_time = 20.0
    # Position-dominant PD: matching HVT escape velocity (high kd) stalls mid-range close.
    kp = 6.0e-5
    kd = 4.0e-3

    def _reference(self, attacker, index, team_size, inp, target=None):
        hvt = target if target is not None else inp.hvt
        lead = min(self.lead_time, max(5.0, np.linalg.norm(hvt.position - attacker.position) / 30.0))
        offset = self._slot_offset(index, inp.capture_radius, inp.safety_distance)
        los = _unit(hvt.position - attacker.position)
        # LOS points from attacker to HVT: positive relative speed closes range.
        ref_vel = hvt.velocity + los * 0.55
        return (
            hvt.position + hvt.velocity * lead + offset,
            ref_vel,
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
        )


class OrbitHoldRedPolicy(_BaseRedPolicy):
    name = Behavior.ORBIT_HOLD.value
    label = "orbit_hold_intercept"
    lead_time = 35.0
    kp = 1.5e-5
    kd = 8.5e-3

    def _reference(self, attacker, index, team_size, inp, target=None):
        hvt = target if target is not None else inp.hvt
        if inp.periodic_reference:
            base_position = np.asarray(inp.periodic_reference["position"], dtype=np.float64)
            base_velocity = np.asarray(inp.periodic_reference["velocity"], dtype=np.float64)
            base_acceleration = np.asarray(inp.periodic_reference["acceleration"], dtype=np.float64)
        else:
            base_position = hvt.position
            base_velocity = hvt.velocity
            base_acceleration = np.zeros(3, dtype=np.float64)
        offset = self._slot_offset(index, inp.capture_radius, inp.safety_distance)
        return (
            base_position + base_velocity * self.lead_time + offset,
            base_velocity.copy(),
            base_acceleration.copy(),
            np.zeros(3, dtype=np.float64),
        )


class PursuitEscapeRedPolicy(_BaseRedPolicy):
    name = Behavior.PURSUIT_ESCAPE.value
    label = "pursuit_escape"
    lead_time = 55.0
    kp = 2.0e-5
    kd = 1.1e-2

    def _reference(self, attacker, index, team_size, inp, target=None):
        hvt = target if target is not None else inp.hvt
        separation = hvt.position - attacker.position
        closing_axis = _unit(separation)
        relative_speed = float(np.dot(hvt.velocity - attacker.velocity, closing_axis))
        lead = min(90.0, max(15.0, self.lead_time + 4.0 * max(relative_speed, 0.0)))
        offset = 0.7 * self._slot_offset(index, inp.capture_radius, inp.safety_distance)
        closure_bias = closing_axis * 7.5e-4
        return (
            hvt.position + hvt.velocity * lead + offset,
            hvt.velocity.copy(),
            np.zeros(3, dtype=np.float64),
            closure_bias,
        )


class EncirclementRedPolicy(_BaseRedPolicy):
    """Form a three-dimensional ring around the blue HVT and close it."""

    name = Behavior.ENCIRCLEMENT.value
    label = "encirclement"
    lead_time = 20.0
    kp = 5.0e-5
    kd = 1.2e-2
    assemble_steps = 20
    close_steps = 40

    def _ring_radius(self, step: int, safety_distance: float) -> float:
        # Keep ring chords ≥ safety_distance for 3 agents: R ≥ safety/√3 ≈ 0.577·safety.
        # Final radius must also be ≤ capture_radius (scenario, typically 100 m) so
        # formed rings can capture without relaxing either limit.
        initial = 2.5 * safety_distance
        final = max(0.58 * safety_distance, 1.0)  # ≈87 m at safety=150 → below 100 m capture
        if step <= self.assemble_steps:
            return float(initial)
        fraction = float(
            np.clip(
                (step - self.assemble_steps) / max(self.close_steps, 1),
                0.0,
                1.0,
            )
        )
        # Accelerate the last third of the close so timeout cannot leave the
        # ring parked outside capture_radius after "formed".
        if fraction > 0.66:
            fraction = 0.66 + (fraction - 0.66) * 1.75
            fraction = float(np.clip(fraction, 0.0, 1.0))
        return float(initial + fraction * (final - initial))

    def _slot(
        self,
        index: int,
        team_size: int,
        inp: RedPolicyInput,
    ) -> Tuple[np.ndarray, float, float]:
        radius = self._ring_radius(inp.step, inp.safety_distance)
        theta = 2.0 * np.pi * index / max(team_size, 1)
        offset = np.array(
            [
                radius * np.cos(theta),
                radius * np.sin(theta),
                0.20 * radius * np.sin(2.0 * theta),
            ],
            dtype=np.float64,
        )
        return offset, float(radius), float(theta)

    def _reference(self, attacker, index, team_size, inp, target=None):
        hvt = target if target is not None else inp.hvt
        offset, _, _ = self._slot(index, team_size, inp)
        center = hvt.position + hvt.velocity * self.lead_time
        return (
            center + offset,
            hvt.velocity.copy(),
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
        )

    def _reference_details(self, index, team_size, inp):
        _, radius, theta = self._slot(index, team_size, inp)
        return {
            "slot": int(index),
            "ring_radius_m": radius,
            "slot_angle_rad": theta,
        }


def _task_layer_config(raw: Optional[Mapping[str, Any]], seed: int) -> TaskLayerConfig:
    cfg = TaskLayerConfig(seed=int(seed))
    if not raw:
        return cfg
    for key, value in raw.items():
        if hasattr(cfg, key):
            setattr(cfg, key, value)
    return cfg


def _comm_config(raw: Optional[Mapping[str, Any]]) -> CommConfig:
    if not raw:
        return CommConfig()
    return CommConfig(
        mode=str(raw.get("comm_mode", raw.get("mode", "full"))),  # type: ignore[arg-type]
        radius_m=float(raw.get("radius_m", 50_000.0)),
        expand_radius=bool(raw.get("expand_radius", False)),
    )


def _decision_layer_config(
    raw: Optional[Mapping[str, Any]],
    *,
    capture_radius: float,
    safety_distance: float,
) -> DecisionLayerConfig:
    cfg = DecisionLayerConfig(
        capture_radius_m=float(capture_radius),
        formation_radius_m=float(max(safety_distance * 2.5, capture_radius * 2.0)),
    )
    if not raw:
        return cfg
    for key, value in raw.items():
        if hasattr(cfg, key):
            setattr(cfg, key, value)
    return cfg


class ContractLayersRedPolicy:
    """Preference auction + decision-layer intents over a base behaviour policy."""

    name = "contract_layers"

    def __init__(
        self,
        base: _BaseRedPolicy,
        *,
        scenario: ScenarioSpec,
    ) -> None:
        self.base = base
        self.scenario = scenario
        task_raw = scenario.task_layer
        self.task_manager = TaskLayerManager(
            cfg=_task_layer_config(task_raw, scenario.seed),
            comm=_comm_config(task_raw),
        )
        self.decision_manager = DecisionLayerManager(
            _decision_layer_config(
                scenario.decision_layer,
                capture_radius=scenario.limits.capture_radius,
                safety_distance=scenario.limits.safety_distance,
            )
        )
        self.comm_runtime = CommRuntimeState(
            mode=str(self.task_manager.comm.mode),
            radius_m=float(self.task_manager.comm.radius_m),
            drop_prob=float(getattr(self.decision_manager.config, "consensus_drop_prob", 0.0)),
            delay_rounds=int(getattr(self.decision_manager.config, "consensus_delay_rounds", 0)),
        )
        self.primary_intent = primary_intent_for_behavior(scenario.behavior)
        self.last_intent_reasons: Dict[str, Dict[str, Any]] = {}
        self.last_comm_event_log: list = []
        self.last_assignment: Dict[str, str] = {}
        self.last_intents: Dict[str, str] = {}
        self.last_auction_rounds = 0
        self.last_demand_mismatch: Dict[str, float] = {}
        self.last_consensus_rounds = 0
        self.intent_switch_count = 0
        self.auction_round_total = 0
        self.consensus_round_total = 0
        self.assignment_history: list = []

    def reset(self) -> None:
        self.task_manager = TaskLayerManager(
            cfg=self.task_manager.cfg,
            comm=self.task_manager.comm,
        )
        self.decision_manager = DecisionLayerManager(self.decision_manager.config)
        self.comm_runtime = CommRuntimeState(
            mode=str(self.task_manager.comm.mode),
            radius_m=float(self.task_manager.comm.radius_m),
            drop_prob=float(getattr(self.decision_manager.config, "consensus_drop_prob", 0.0)),
            delay_rounds=int(getattr(self.decision_manager.config, "consensus_delay_rounds", 0)),
        )
        self.last_intent_reasons = {}
        self.last_comm_event_log = []
        self.last_assignment = {}
        self.last_intents = {}
        self.last_auction_rounds = 0
        self.last_demand_mismatch = {}
        self.last_consensus_rounds = 0
        self.intent_switch_count = 0
        self.auction_round_total = 0
        self.consensus_round_total = 0
        self.assignment_history = []

    def compute(self, inp: RedPolicyInput) -> RedPolicyOutput:
        hvts = _resolve_hvts(inp)
        if self.task_manager.cfg.perturbation_model=="multisource":
            self.task_manager.cfg.epoch_time_s=float(inp.time)
        agents = [
            AgentSpec(
                agent_id=craft.craft_id,
                position=craft.position.copy(),
                velocity=craft.velocity.copy(),
                fuel=float(craft.fuel),
                alive=bool(craft.alive),
            )
            for craft in sorted(inp.attackers.values(), key=lambda item: item.craft_id)
            if craft.alive
        ]
        hvt_specs = []
        alive_count = sum(1 for cid in hvts if hvts[cid].alive)
        time_frac = (float(inp.step) / max(float(self.scenario.max_steps), 1.0)
                     if self.scenario.max_steps is not None else 0.0)
        for craft_id in sorted(hvts):
            craft = hvts[craft_id]
            cfg = next((item for item in self.scenario.hvts if item.craft_id == craft_id), None)
            urgency = 1.0
            # Only amplify the sole remaining HVT — never starve a still-alive
            # second target while both are outstanding.
            if craft.alive and alive_count == 1:
                urgency = 1.0 + 1.5 * time_frac + 0.75
            spec = HVTSpec(
                hvt_id=craft_id,
                position=craft.position.copy(),
                velocity=craft.velocity.copy(),
                value=float(craft.value),
                resource_demand=int(craft.resource_demand),
                alive=bool(craft.alive),
                mission_urgency=float(urgency),
            )
            hvt_specs.append(spec)
        failed = list(inp.hvt_failed_ids)
        for event in inp.events_this_step:
            et = str(event.get("type") or event.get("event_type") or "")
            if et in ("hvt_failed", "hvt_captured", "hvt_escaped"):
                involved = event.get("involved") or ()
                for craft_id in involved:
                    if craft_id in hvts:
                        failed.append(str(craft_id))

        # Apply scripted communication events at this step (task/decision graphs).
        scripted_now = events_at_step(self.scenario.scripted_events, int(inp.step))
        before_comm = self.comm_runtime.snapshot()
        comm_applied = self.comm_runtime.apply_events(scripted_now)
        self.last_comm_event_log = list(comm_applied)
        # Sync live configs from runtime state.
        self.task_manager.comm = CommConfig(
            mode=self.comm_runtime.mode,  # type: ignore[arg-type]
            radius_m=float(self.comm_runtime.radius_m),
            expand_radius=False,
        )
        self.decision_manager.config.consensus_drop_prob = float(self.comm_runtime.drop_prob)
        self.decision_manager.config.consensus_delay_rounds = int(self.comm_runtime.delay_rounds)

        events: Dict[str, Any] = {"hvt_failed": sorted(set(failed))}
        if any(event_type_of(ev) in ("comm_degrade", "topology_switch") for ev in scripted_now):
            events["topology_changed"] = True
            events["communication_before"] = before_comm
            events["communication_after"] = self.comm_runtime.snapshot()
        if any(event_type_of(ev) == "packet_loss_change" for ev in scripted_now):
            events["packet_loss_changed"] = True
        if any(event_type_of(ev) == "delay_change" for ev in scripted_now):
            events["delay_changed"] = True

        assignment_result = self.task_manager.maybe_reallocate(
            self.task_manager.last_result,
            agents,
            hvt_specs,
            events=events,
            comm=self.task_manager.comm,
        )
        # Multi-HVT mission closure: once only one alive HVT remains, force a
        # unanimous assignment so residual Δv budget is not split across ghosts.
        alive_hvt_ids = [h.hvt_id for h in hvt_specs if h.alive]
        if len(alive_hvt_ids) == 1:
            sole = alive_hvt_ids[0]
            forced = {a.agent_id: sole for a in agents if a.alive}
            if forced and forced != dict(assignment_result.assignment):
                from orbital_game.task_layer.assignment_override import evaluate_assignment_override
                assignment_result = evaluate_assignment_override(
                    assignment_result, forced, agents, hvt_specs, self.task_manager.cfg,
                    "sole_remaining_hvt_focus")
                self.task_manager.last_result = assignment_result
        elif len(alive_hvt_ids) >= 2:
            # Coverage repair: never leave an alive HVT with zero attackers when
            # there are at least as many alive attackers as alive HVTs.
            assign = dict(assignment_result.assignment)
            alive_agents = [a for a in agents if a.alive]
            if len(alive_agents) >= len(alive_hvt_ids):
                covered = {hid: [] for hid in alive_hvt_ids}
                for aid, hid in assign.items():
                    if hid in covered:
                        covered[hid].append(aid)
                uncovered = [hid for hid, members in covered.items() if not members]
                for hid in uncovered:
                    # Steal from the most crowded target the agent closest to hid.
                    crowded = max(covered.items(), key=lambda kv: len(kv[1]))
                    if len(crowded[1]) <= 1:
                        break
                    hvt = next(h for h in hvt_specs if h.hvt_id == hid)
                    donor = min(
                        crowded[1],
                        key=lambda aid: float(
                            np.linalg.norm(
                                next(a for a in alive_agents if a.agent_id == aid).position
                                - hvt.position
                            )
                        ),
                    )
                    crowded[1].remove(donor)
                    covered[hid].append(donor)
                    assign[donor] = hid
                if assign != dict(assignment_result.assignment):
                    from orbital_game.task_layer.assignment_override import evaluate_assignment_override
                    assignment_result = evaluate_assignment_override(
                        assignment_result, assign, agents, hvt_specs, self.task_manager.cfg,
                        "multi_hvt_coverage_repair")
                    self.task_manager.last_result = assignment_result
        self.last_assignment = dict(assignment_result.assignment)
        self.last_auction_rounds = int(assignment_result.auction_rounds)
        self.last_demand_mismatch = {
            key: float(value) for key, value in assignment_result.demand_mismatch.items()
        }
        self.auction_round_total += int(assignment_result.auction_rounds)
        self.assignment_history.append(dict(assignment_result.assignment))

        agent_snaps = {
            craft.craft_id: AgentSnapshot(
                agent_id=craft.craft_id,
                position=craft.position.copy(),
                velocity=craft.velocity.copy(),
                fuel=float(craft.fuel),
                alive=bool(craft.alive),
            )
            for craft in inp.attackers.values()
            if craft.alive
        }
        target_snaps = {}
        for craft in hvts.values():
            cfg = next((item for item in self.scenario.hvts if item.craft_id == craft.craft_id), None)
            target_snaps[craft.craft_id] = TargetSnapshot(
                target_id=craft.craft_id,
                position=craft.position.copy(),
                velocity=craft.velocity.copy(),
                alive=bool(craft.alive),
                threat=float(craft.value),
                acceleration=(
                    np.asarray(inp.known_target_accelerations[craft.craft_id], dtype=np.float64).copy()
                    if craft.craft_id in inp.known_target_accelerations
                    else None
                ),
            )
        forced_intents, intent_reasons = select_intents_with_primary(
            primary=self.primary_intent,
            agent_snaps=agent_snaps,
            target_snaps=target_snaps,
            assignments=assignment_result.assignment,
            config=self.decision_manager.config,
            critical_margin=float(
                getattr(self.decision_manager.config, "intent_hysteresis", 0.14) + 0.45
            ),
        )
        self.last_intent_reasons = intent_reasons
        # P35 uses the scenario chief mean motion; refresh it from the actual
        # environment tick rather than leaving a hidden fixed default.
        self.decision_manager.config.mean_motion = float(inp.mean_motion)
        decisions = self.decision_manager.step(
            agent_snaps,
            target_snaps,
            assignment_result.assignment,
            assignment_result.communication_graph,
            inp.step,
            forced_intents=forced_intents,
        )
        consensus = self.decision_manager.last_consensus
        self.last_consensus_rounds = int(consensus.message_rounds) if consensus is not None else 0
        self.consensus_round_total += self.last_consensus_rounds

        intent_map = {aid: decision.discrete_intent for aid, decision in decisions.items()}
        for aid, intent in intent_map.items():
            if aid in self.last_intents and self.last_intents[aid] != intent:
                self.intent_switch_count += 1
        self.last_intents = dict(intent_map)

        actions: Dict[str, np.ndarray] = {}
        assignments: Dict[str, str] = {}
        labels: Dict[str, str] = {}
        meta: Dict[str, dict] = {}
        references: Dict[str, ReferenceState] = {}
        active_attackers = [craft for craft in inp.attackers.values() if craft.alive]
        ordered_ids = sorted(inp.attackers)
        coalition_index: Dict[str, Dict[str, int]] = {}
        for aid, hid in assignment_result.assignment.items():
            members = sorted(
                other for other, target in assignment_result.assignment.items() if target == hid
            )
            coalition_index.setdefault(hid, {})
            if aid in members:
                coalition_index[hid][aid] = members.index(aid)

        for craft_id in ordered_ids:
            attacker = inp.attackers[craft_id]
            if not attacker.alive:
                continue
            target_id = assignment_result.assignment.get(craft_id, inp.hvt.craft_id)
            target = _resolve_target(inp, target_id)
            decision = decisions.get(craft_id)
            intent = decision.discrete_intent if decision is not None else self.base.label
            slot = coalition_index.get(target_id, {}).get(craft_id, ordered_ids.index(craft_id))
            team_size = max(len(coalition_index.get(target_id, {})), 1)
            reference_position, reference_velocity, reference_acceleration, extra = self._intent_reference(
                attacker,
                slot,
                team_size,
                inp,
                target=target,
                intent=intent,
                continuous=(decision.continuous_parameters if decision is not None else {}),
            )
            extra += _attacker_repulsion(attacker, active_attackers, inp.safety_distance)
            actions[craft_id] = _tracking_delta_v(
                attacker,
                reference_position,
                reference_velocity,
                reference_acceleration,
                n=inp.mean_motion,
                dt=inp.dt,
                max_impulse=inp.max_impulse,
                kp=self.base.kp,
                kd=self.base.kd,
                extra_acceleration=extra,
            )
            intercept_diagnostic = None
            target_forecast = inp.predicted_blue_states.get(target.craft_id)
            if str(intent) in ("pursuit", "intercept") and target_forecast is not None:
                cutoff_dv, intercept_diagnostic = _constant_control_intercept(
                    attacker,
                    target_forecast,
                    mean_motion=inp.mean_motion,
                    dt=inp.dt,
                    max_impulse=inp.max_impulse,
                    capture_radius=inp.capture_radius,
                )
                current_range = float(np.linalg.norm(target.position - attacker.position))
                cutoff_norm = float(np.linalg.norm(cutoff_dv))
                physical_cap = min(inp.max_impulse, max(attacker.fuel, 0.0))
                if current_range > 1.5 * inp.capture_radius and cutoff_norm > 1.0e-12:
                    cutoff_dv = cutoff_dv * (physical_cap / cutoff_norm)
                # Retain close-range collision avoidance, but use the CW
                # cut-off command as the long-range pursuit law.
                cutoff_dv = cutoff_dv + extra * inp.dt
                actions[craft_id] = clip_delta_v(
                    cutoff_dv, attacker.fuel, inp.max_impulse
                )
            assignments[craft_id] = target.craft_id
            labels[craft_id] = str(intent)
            cont = dict(decision.continuous_parameters) if decision is not None else {}
            # Canonical ring field.
            if "ring_radius_m" not in cont and "ring_radius" in cont:
                cont["ring_radius_m"] = float(cont.pop("ring_radius"))
            elif "ring_radius" in cont:
                cont.pop("ring_radius", None)
            if all(k in cont for k in ("encircle_anchor_x", "encircle_anchor_y", "encircle_anchor_z")):
                cont["encircle_anchor_xyz"] = [
                    float(cont["encircle_anchor_x"]),
                    float(cont["encircle_anchor_y"]),
                    float(cont["encircle_anchor_z"]),
                ]
            cont["target_id"] = target.craft_id
            payoffs = dict(decision.payoff_terms) if decision is not None else {}
            phase = (None if not inp.periodic_reference or inp.periodic_reference.get("phase") is None
                     else float(inp.periodic_reference["phase"]))
            details = {
                "discrete_intent": intent,
                "continuous_parameters": cont,
                "payoff_terms": payoffs,
                "auction_rounds": int(assignment_result.auction_rounds),
                "demand_mismatch": dict(self.last_demand_mismatch),
                "consensus_rounds": self.last_consensus_rounds,
                "consensus_state": decision.consensus_state if decision is not None else "disabled",
                "critical_state_score": (
                    float(decision.critical_state_score) if decision is not None else 0.0
                ),
                "confidence": float(decision.confidence) if decision is not None else 0.0,
                "ring_radius_m": cont.get("ring_radius_m"),
                "encircle_anchor_xyz": cont.get("encircle_anchor_xyz"),
                "target_id": target.craft_id,
                "phase": phase,
                "blue_prediction_model": inp.blue_prediction_model,
                "pursuit_cutoff": intercept_diagnostic,
            }
            meta[craft_id] = {
                "target_id": target.craft_id,
                "behavior": intent,
                "reference_position": reference_position.copy(),
                "reference_velocity": reference_velocity.copy(),
                "reference_acceleration": reference_acceleration.copy(),
                "phase": phase,
                **details,
            }
            references[craft_id] = ReferenceState(
                target_id=target.craft_id,
                intent=str(intent),
                position=reference_position.copy(),
                velocity=reference_velocity.copy(),
                acceleration=reference_acceleration.copy(),
                phase=phase,
                metadata=dict(details),
            )
        output = RedPolicyOutput(
            actions_dv=actions,
            assignments=assignments,
            behavior_labels=labels,
            meta=meta,
            reference_states=references,
        )
        output.meta["_contract_layers"] = {
            "assignment": dict(assignment_result.assignment),
            "auction_rounds": int(assignment_result.auction_rounds),
            "auction_round_total": int(self.auction_round_total),
            "intent_switches": int(self.intent_switch_count),
            "consensus_rounds": int(self.last_consensus_rounds),
            "consensus_round_total": int(self.consensus_round_total),
            "demand_mismatch": dict(self.last_demand_mismatch),
            "coalitions": {key: list(value) for key, value in assignment_result.coalitions.items()},
            "total_benefit": float(assignment_result.total_benefit),
            "coalition_values": dict(assignment_result.coalition_values),
            "individual_utilities": dict(assignment_result.individual_utilities),
            "assignment_origin": assignment_result.assignment_origin,
            "pre_intervention_assignment": dict(assignment_result.pre_intervention_assignment),
            "intervention_changes": assignment_result.intervention_changes,
            "auction_converged": bool(assignment_result.converged),
            "global_converged": bool(assignment_result.global_converged),
            "convergence_reason": assignment_result.convergence_reason,
            "reallocation_reason": assignment_result.reallocation_reason,
            "max_unilateral_gain": float(assignment_result.max_unilateral_gain),
            "primary_intent": self.primary_intent,
            "intent_reasons": dict(self.last_intent_reasons),
            "communication_graph": {
                k: list(v) for k, v in assignment_result.communication_graph.items()
            },
            "comm_runtime": self.comm_runtime.snapshot(),
            "comm_events_applied": list(self.last_comm_event_log),
        }
        return output

    def _intent_reference(
        self,
        attacker: CraftView,
        index: int,
        team_size: int,
        inp: RedPolicyInput,
        *,
        target: CraftView,
        intent: str,
        continuous: Mapping[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        intent_key = str(intent).lower()
        capture_r = float(inp.capture_radius)
        separation0 = target.position - attacker.position
        distance0 = float(np.linalg.norm(separation0))
        if intent_key in ("encirclement", "encircle"):
            radius = float(continuous.get("ring_radius_m", continuous.get("ring_radius", max(inp.safety_distance * 2.0, 200.0))))
            # Terminal shrink: once close, pull ring toward capture_radius so
            # formed rings can satisfy capture (min≤capture_radius) without
            # changing scenario capture_radius itself.
            if distance0 < max(6.0 * capture_r, 800.0):
                radius = float(
                    max(
                        capture_r,
                        radius * float(np.clip(distance0 / max(8.0 * capture_r, 1.0), 0.35, 1.0)),
                    )
                )
            # Prefer optimized anchors from decision layer (B5); fallback to sector.
            if all(k in continuous for k in ("encircle_anchor_x", "encircle_anchor_y", "encircle_anchor_z")):
                anchor = np.array(
                    [
                        float(continuous["encircle_anchor_x"]),
                        float(continuous["encircle_anchor_y"]),
                        float(continuous["encircle_anchor_z"]),
                    ],
                    dtype=np.float64,
                )
                lead = 10.0
                return (
                    anchor + target.velocity * lead,
                    target.velocity.copy(),
                    np.zeros(3, dtype=np.float64),
                    np.zeros(3, dtype=np.float64),
                )
            sector = float(continuous.get("sector_id", index))
            # Stage-aware timing: later stages tighten ring.
            stage = float(continuous.get("stage_id", 0.0))
            radius = radius * float(np.clip(1.0 - 0.08 * stage, 0.7, 1.0))
            theta = 2.0 * np.pi * (sector if sector >= 0 else index) / max(team_size, 1)
            offset = np.array(
                [
                    radius * np.cos(theta),
                    radius * np.sin(theta),
                    0.15 * radius * np.sin(2.0 * theta),
                ],
                dtype=np.float64,
            )
            lead = 15.0
            return (
                target.position + target.velocity * lead + offset,
                target.velocity.copy(),
                np.zeros(3, dtype=np.float64),
                np.zeros(3, dtype=np.float64),
            )

        # HJI / Lyapunov biased approach for intercept and pursuit.
        # Terminal phase: shrink lead & kill slot offset so closest approach
        # does not reopen; time-to-go shapes aggressiveness without changing
        # physical capture_radius / safety_distance.
        capture_r = float(inp.capture_radius)
        separation = target.position - attacker.position
        distance = float(np.linalg.norm(separation))
        closing_axis = _unit(separation)
        rel_vel = target.velocity - attacker.velocity
        closing_speed = float(np.dot(closing_axis, -rel_vel))  # >0 when closing
        ttg = distance / max(closing_speed, 0.05)
        slot = self.base._slot_offset(index, inp.capture_radius, inp.safety_distance)
        # The MIP sector assignment must affect the executed reference, rather
        # than remaining diagnostic-only.  Keep one capture-axis leader; place
        # flankers on their selected physical sectors and tighten by stage.
        sector_id = int(round(float(continuous.get("sector_id", -1.0))))
        sector_count = max(1, int(round(float(continuous.get("sector_count", 6.0)))))
        stage_id = max(0.0, float(continuous.get("stage_id", 0.0)))
        if index > 0 and 0 <= sector_id < sector_count:
            angle = -np.pi + (sector_id + 0.5) * 2.0 * np.pi / sector_count
            magnitude = 1.15 * float(inp.safety_distance) * float(
                np.clip(1.0 - 0.15 * stage_id, 0.65, 1.0)
            )
            z_sign = -1.0 if index % 2 else 1.0
            slot = np.array(
                [
                    magnitude * np.cos(angle),
                    magnitude * np.sin(angle),
                    0.35 * z_sign * magnitude,
                ],
                dtype=np.float64,
            )
        # Primary interceptor (index 0) and terminal phase: aim at HVT, not flank.
        if intent_key == "intercept":
            if index == 0 or distance < max(8.0 * capture_r, 900.0):
                slot = slot * float(np.clip(distance / max(12.0 * capture_r, 1.0) - 0.2, 0.0, 1.0))
            lead = float(np.clip(0.45 * ttg, 4.0, 30.0))
        else:
            lead = float(np.clip(0.75 * ttg, 10.0, 70.0))
        hji = float(continuous.get("hji_value", 0.0))
        lead = float(np.clip(lead + 0.03 * hji, 5.0, 90.0))
        lyap = np.array(
            [
                float(continuous.get("lyapunov_accel_x", 0.0)),
                float(continuous.get("lyapunov_accel_y", 0.0)),
                float(continuous.get("lyapunov_accel_z", 0.0)),
            ],
            dtype=np.float64,
        )
        hji_u = np.array(
            [
                float(continuous.get("hji_u_pursuer_x", 0.0)),
                float(continuous.get("hji_u_pursuer_y", 0.0)),
                float(continuous.get("hji_u_pursuer_z", 0.0)),
            ],
            dtype=np.float64,
        )
        # Terminal capture pull: grow as range shrinks (no radius cheating).
        terminal = float(np.clip((6.0 * capture_r) / max(distance, capture_r), 0.0, 3.0))
        bias_scale = 0.55 if intent_key == "intercept" else 0.65
        # Sole-remaining HVT: stronger LOS pull so post-capture retarget closes.
        alive_hvt_n = sum(1 for c in inp.hvts.values() if c.alive) if getattr(inp, "hvts", None) else 1
        sole_chase = alive_hvt_n <= 1
        if sole_chase:
            terminal = min(5.0, terminal + 2.0)
            lead = float(np.clip(lead * 0.45, 2.0, max(lead, 2.0)))
            slot = slot * 0.05
            bias_scale = max(bias_scale, 0.95)
        approach_bias = closing_axis * (
            6.0e-4 + bias_scale * 1.5e-4 * min(hji, 50.0) + terminal * 4.0e-4
        )
        lyap_norm = float(np.linalg.norm(lyap))
        physical_accel = float(inp.max_impulse) / max(float(inp.dt), 1.0e-9)
        if lyap_norm > 1e-12:
            approach_bias = approach_bias + (lyap / lyap_norm) * min(
                lyap_norm, 0.20 * physical_accel
            )
        hji_norm = float(np.linalg.norm(hji_u))
        if hji_norm > 1e-12:
            # HJI uses an internal acceleration grid (typically 0.5 m/s²),
            # while the scenario may allow only 0.01 m/s².  Use its direction
            # inside the real budget; raw addition used to saturate every step
            # and erase the reference/formation terms.
            approach_bias = approach_bias + (hji_u / hji_norm) * (
                0.30 * physical_accel
            )
        # Predicted intercept point along LOS with shortened lead near capture.
        pred = target.position + target.velocity * lead
        if distance > 1e-9:
            ref_pos = pred + 0.35 * slot
        else:
            ref_pos = target.position + 0.35 * slot
        # Keep reference inside a soft capture funnel once close.
        if intent_key == "intercept" and distance < 4.0 * capture_r:
            ref_pos = target.position + target.velocity * min(lead, 8.0)
        # Aim reference inside the current range (not beyond craft→HVT midpoint)
        # so ADMM tracking pulls inward instead of hovering on a far lead point.
        # Sole-chase: shrink undershoot so retarget midcourse is not soft-capped
        # hundreds of metres short of the remaining HVT.
        if intent_key == "intercept" and distance > 1e-9:
            aim = target.position + target.velocity * min(lead, 12.0)
            ref_pos = aim + 0.15 * slot
            if sole_chase:
                pull = min(0.06 * distance, 80.0)
            else:
                pull = min(0.22 * distance, 550.0)
            ref_pos = ref_pos - closing_axis * pull
        # Do not ask the PD/ADMM tracker to match HVT escape velocity — that
        # cancels closing Δv mid-range. Bias reference velocity along LOS.
        if intent_key == "intercept":
            # closing_axis points from attacker to target. A positive relative
            # speed on this axis closes range; the old minus sign commanded
            # recession, especially after switching to the next HVT.
            close_spd = 0.45 + 0.30 * terminal
            if sole_chase:
                close_spd = max(close_spd, 0.85 + 0.25 * terminal)
            ref_vel = target.velocity + closing_axis * float(
                np.clip(close_spd, 0.45, 1.6)
            )
        else:
            # A minimum-time pursuit reference must retain positive closing
            # speed. Matching the escaping HVT velocity made the tracker brake
            # as soon as it approached that velocity, leaving only a small
            # feed-forward bias and causing deterministic boundary escapes.
            pursuit_close_spd = float(np.clip(0.85 + 0.15 * terminal, 0.85, 1.35))
            ref_vel = target.velocity + closing_axis * pursuit_close_spd
        return (
            ref_pos,
            ref_vel,
            np.zeros(3, dtype=np.float64),
            approach_bias,
        )


def create_red_policy(
    behavior: Union[Behavior, str, ScenarioSpec],
    scenario: Optional[ScenarioSpec] = None,
) -> RedOffensePolicy:
    if isinstance(behavior, ScenarioSpec):
        scenario = behavior
        parsed = behavior.behavior
    else:
        try:
            parsed = behavior if isinstance(behavior, Behavior) else Behavior(str(behavior))
        except ValueError as exc:
            raise ValueError(f"unsupported red-offense behavior: {behavior!r}") from exc
    if scenario is not None and scenario.behavior_strategy:
        from .strategy_library import create_behavior_strategy
        return create_behavior_strategy(scenario.behavior_strategy, scenario.strategy_parameters)
    policies = {
        Behavior.CONFRONT: ConfrontRedPolicy,
        Behavior.ORBIT_HOLD: OrbitHoldRedPolicy,
        Behavior.NOMINAL_HOLD: OrbitHoldRedPolicy,
        Behavior.PURSUIT_ESCAPE: PursuitEscapeRedPolicy,
        Behavior.ENCIRCLEMENT: EncirclementRedPolicy,
    }
    base = policies[parsed]()
    if scenario is not None and scenario.enable_contract_layers:
        return ContractLayersRedPolicy(base, scenario=scenario)
    return base


def _hvt_rule_anchor(hvt_view, scenario, inp):
    """Recover a target's own epoch/reference, including mid-episode additions.

    A new ID must never inherit the scenario primary target's trajectory.
    Position/velocity events update its reference at the actual event epoch.
    """
    initial = next((c for c in scenario.hvts if c.craft_id == hvt_view.craft_id), None)
    pos = initial.position.copy() if initial is not None else hvt_view.position.copy()
    vel = initial.velocity.copy() if initial is not None else hvt_view.velocity.copy()
    epoch = 0. if initial is not None else inp.time
    from .scripted_events import event_step_of, event_type_of
    events = sorted(scenario.scripted_events,key=event_step_of)
    for event in events:
        cid = str(event.get("craft_id") or event.get("hvt_id") or "")
        t = event_step_of(event)*scenario.dt
        if cid != hvt_view.craft_id or t > inp.time:
            continue
        kind = event_type_of(event)
        if kind not in ("hvt_spawn","spawn_hvt","hvt_add","hvt_maneuver","hvt_relocate","hvt_move"):
            continue
        if kind in ("hvt_spawn","spawn_hvt","hvt_add"):
            pos = np.asarray(event.get("position",[0.,-800.,0.]),dtype=float).copy()
            vel = np.asarray(event.get("velocity",[0.,.25,0.]),dtype=float).copy()
            epoch = t
            continue
        pos = pos + vel*(t-epoch)
        if "position" in event: pos = np.asarray(event["position"],dtype=float).copy()
        if "velocity" in event: vel = np.asarray(event["velocity"],dtype=float).copy()
        if "delta_position" in event: pos += np.asarray(event["delta_position"],dtype=float)
        if "delta_velocity" in event: vel += np.asarray(event["delta_velocity"],dtype=float)
        epoch = t
    return pos+vel*(inp.time-epoch),vel


def compute_blue_opposition(
    inp: RedPolicyInput,
    scenario: ScenarioSpec,
) -> Tuple[Dict[str, np.ndarray], Dict[str, dict], Optional[dict]]:
    """Generate blue defender and HVT delta-v commands.

    The function is kept explicit in the runner rather than hidden inside the
    environment: outcomes are physics-based, while both teams' rule controls
    remain inspectable and replaceable.
    """

    commands: Dict[str, np.ndarray] = {}
    meta: Dict[str, dict] = {}
    active_attackers = [craft for craft in inp.attackers.values() if craft.alive]
    hvt_reference: Optional[dict] = None
    hvts = _resolve_hvts(inp)

    for hvt_id, hvt_view in sorted(hvts.items()):
        if not hvt_view.alive:
            continue
        if scenario.behavior in (Behavior.ORBIT_HOLD, Behavior.NOMINAL_HOLD) and hvt_id == scenario.hvt.craft_id:
            if scenario.behavior is Behavior.ORBIT_HOLD:
                assert scenario.periodic_reference is not None
                hvt_reference = periodic_reference_state(scenario.periodic_reference, inp.time)
            else:
                hvt_reference = {"position": np.zeros(3), "velocity": np.zeros(3),
                                 "acceleration": np.zeros(3), "phase": None}
            hvt_dv = _tracking_delta_v(
                hvt_view,
                hvt_reference["position"],
                hvt_reference["velocity"],
                hvt_reference["acceleration"],
                n=inp.mean_motion,
                dt=inp.dt,
                max_impulse=inp.max_impulse,
                kp=2.2e-5,
                kd=1.1e-2,
            )
            meta[hvt_id] = {
                "behavior": ("controlled_nominal_hold" if scenario.behavior is Behavior.NOMINAL_HOLD
                             else "controlled_periodic_hold"),
                "target_id": None,
                "reference_position": hvt_reference["position"].copy(),
                "reference_velocity": hvt_reference["velocity"].copy(),
                "reference_acceleration": hvt_reference["acceleration"].copy(),
                "phase": hvt_reference["phase"],
                "control": "CW_feedforward_plus_PD",
            }
        elif scenario.behavior in (Behavior.CONFRONT, Behavior.ENCIRCLEMENT):
            ref_position, ref_velocity = _hvt_rule_anchor(hvt_view,scenario,inp)
            ref_acceleration = np.zeros(3, dtype=np.float64)
            hvt_dv = _tracking_delta_v(
                hvt_view,
                ref_position,
                ref_velocity,
                ref_acceleration,
                n=inp.mean_motion,
                dt=inp.dt,
                max_impulse=inp.max_impulse,
                kp=1.1e-5,
                kd=7.0e-3,
            )
            meta[hvt_id] = {
                "behavior": "confronting_hvt",
                "target_id": None,
                "reference_position": ref_position.copy(),
                "reference_velocity": ref_velocity.copy(),
                "reference_acceleration": ref_acceleration,
                "phase": None,
            }
        else:
            if active_attackers:
                nearest = min(
                    active_attackers,
                    key=lambda craft: float(np.linalg.norm(craft.position - hvt_view.position)),
                )
                away = _unit(hvt_view.position - nearest.position, np.array([0.0, 1.0, 0.25]))
                lateral = _unit(np.cross(away, np.array([0.0, 0.0, 1.0])), np.array([1.0, 0.0, 0.0]))
                requested_accel = 7.0e-3 * away + 1.5e-3 * np.sin(inp.time / 90.0) * lateral
                # B4: inject reduced-HJI optimal evader LOS acceleration into env chain.
                try:
                    from orbital_game.decision_layer.differential import hji_optimal_controls
                    from orbital_game.decision_layer.types import DecisionLayerConfig

                    pursuer_state = np.concatenate(
                        [nearest.position, nearest.velocity]
                    )
                    evader_state = np.concatenate(
                        [hvt_view.position, hvt_view.velocity]
                    )
                    hji_ctrl = hji_optimal_controls(
                        pursuer_state,
                        evader_state,
                        config=DecisionLayerConfig(hji_grid_n=10, hji_iters=8),
                    )
                    # Blue HVT remains rule-controlled in the business chain.
                    # The evader saddle control is diagnostic/predictive only;
                    # injecting its raw 0.45 m/s² internal-grid value into a
                    # 0.01 m/s² environment made it override the declared rule.
                    escape_diag = {
                        "hji_u_evader": np.asarray(hji_ctrl["u_evader_xyz"]).tolist(),
                        "hji_saddle_residual": float(hji_ctrl["saddle_residual"]),
                        "hji_value": float(hji_ctrl["value"]),
                        "hji_applied_to_blue_command": False,
                    }
                except Exception:
                    escape_diag = {}
                hvt_dv = clip_delta_v(requested_accel * inp.dt, hvt_view.fuel, inp.max_impulse)
                target_id = nearest.craft_id
            else:
                hvt_dv = np.zeros(3, dtype=np.float64)
                target_id = None
                escape_diag = {}
            meta[hvt_id] = {
                "behavior": "active_escape",
                "target_id": target_id,
                "reference_position": None,
                "reference_velocity": None,
                "reference_acceleration": None,
                "phase": None,
                **escape_diag,
            }
        commands[hvt_id] = hvt_dv

    defender_ids = sorted(inp.defenders)
    physical_key = lambda c: (*c.position.tolist(), *c.velocity.tolist(), c.craft_id)
    primary_hvt = min((c for c in hvts.values() if c.alive),key=physical_key,default=inp.hvt)
    if active_attackers:
        threat_center = np.mean([craft.position for craft in active_attackers], axis=0)
        toward_threat = _unit(threat_center - primary_hvt.position, np.array([0.0, -1.0, 0.0]))
    else:
        toward_threat = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    lateral = _unit(np.cross(toward_threat, np.array([0.0, 0.0, 1.0])), np.array([1.0, 0.0, 0.0]))
    normal = _unit(np.cross(toward_threat, lateral), np.array([0.0, 0.0, 1.0]))

    active_defenders = [craft for craft in inp.defenders.values() if craft.alive]
    alive_hvts = sorted((craft for craft in hvts.values() if craft.alive),key=physical_key)
    threat_selection = (scenario.blue_target_selection == "midterm_threat_v1" and
                        scenario.blue_defense_mode in ("path_block", "predictive_intercept"))
    threat_targets, threat_slots, threat_diagnostic = {}, {}, {}
    if threat_selection:
        from .blue_threat import select_blue_targets
        threat_targets, threat_slots, threat_diagnostic = select_blue_targets(
            active_attackers, active_defenders, primary_hvt, scenario.blue_defense_mode,
            scenario.limits.capture_radius, lateral, max(scenario.limits.safety_distance, 160.0))
    for index, defender_id in enumerate(defender_ids):
        defender = inp.defenders[defender_id]
        if not defender.alive:
            continue
        nearest: Optional[CraftView] = None
        nearest_distance = float("inf")
        # Deterministic one-to-one assignment prevents all defenders collapsing
        # onto the same red attacker in 3v2/3v3 engagement phases.
        if threat_selection:
            nearest = threat_targets.get(defender_id)
            if nearest is not None:
                nearest_distance = float(np.linalg.norm(nearest.position - defender.position))
        elif active_attackers:
            ordered_attackers = sorted(active_attackers, key=lambda craft: craft.craft_id)
            candidate = ordered_attackers[index % len(ordered_attackers)]
            nearest = candidate
            nearest_distance = float(np.linalg.norm(candidate.position - defender.position))
        engage_distance = max(5.0 * scenario.limits.intercept_radius, 550.0)
        defense_mode = scenario.blue_defense_mode
        guard_hvt = (
            alive_hvts[index % len(alive_hvts)]
            if alive_hvts
            else primary_hvt
        )
        if defense_mode == "path_block" and nearest is not None:
            # Block the red-to-HVT approach corridor, with separated slots.
            slot_scalar = index - 0.5 * (len(defender_ids) - 1)
            if threat_selection:
                slot_scalar = threat_slots[defender_id]
            corridor = nearest.position + 0.65 * (guard_hvt.position - nearest.position)
            ref_position = corridor + lateral * slot_scalar * max(scenario.limits.safety_distance, 160.0)
            ref_velocity = 0.35 * nearest.velocity + 0.65 * guard_hvt.velocity
            label = "block_red_approach_path"
            target_id = nearest.craft_id
            kp, kd = 1.5e-5, 8.0e-3
        elif defense_mode == "predictive_intercept" and nearest is not None:
            ref_position = nearest.position + nearest.velocity * 20.0
            ref_velocity = nearest.velocity
            label = "predictive_intercept_red_attacker"
            target_id = nearest.craft_id
            kp, kd = 2.0e-5, 1.0e-2
        elif nearest is not None and nearest_distance <= engage_distance:
            ref_position = nearest.position + nearest.velocity * 20.0
            ref_velocity = nearest.velocity
            label = "intercept_red_attacker"
            target_id = nearest.craft_id
            kp, kd = 2.0e-5, 1.0e-2
        else:
            slot_scalar = index - 0.5 * (len(defender_ids) - 1)
            shield_radius = max(3.0 * scenario.limits.intercept_radius, 260.0)
            ref_position = (
                guard_hvt.position
                + toward_threat * shield_radius
                + lateral * slot_scalar * max(scenario.limits.safety_distance, 160.0)
                + normal * (45.0 if index % 2 else -45.0)
            )
            ref_velocity = guard_hvt.velocity
            label = "protect_hvt_formation"
            target_id = guard_hvt.craft_id
            kp, kd = 1.5e-5, 8.0e-3
        ref_acceleration = np.zeros(3, dtype=np.float64)
        commands[defender_id] = _tracking_delta_v(
            defender,
            ref_position,
            ref_velocity,
            ref_acceleration,
            n=inp.mean_motion,
            dt=inp.dt,
            max_impulse=inp.max_impulse,
            kp=kp,
            kd=kd,
            extra_acceleration=_attacker_repulsion(
                defender,
                [*active_defenders, *alive_hvts],
                scenario.limits.safety_distance,
            ),
        )
        meta[defender_id] = {
            "behavior": label,
            "target_id": target_id,
            "reference_position": ref_position.copy(),
            "reference_velocity": ref_velocity.copy(),
            "reference_acceleration": ref_acceleration,
            "phase": None,
        }
        if threat_selection:
            meta[defender_id]["target_selection"] = threat_diagnostic

    return commands, meta, hvt_reference
