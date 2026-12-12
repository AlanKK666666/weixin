"""Opt-in three-scene midterm integration with a common pulse/time contract.

This is an integration harness for the red module. Blue behaviours are explicit
rules in business mode; joint mode executes solved red *and* blue commands.
Historic ZOH experiments and their evidence are deliberately untouched.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..action_layer import ActionLayerConfig, ActionLayerController
from ..core.dynamics import CWDynamics
from .environment import DEFAULT_MU, DEFAULT_REF_A, RedOffenseEnv
from .interface import RedPolicyOutput, clip_delta_v, parse_policy_input
from .joint_validation import solve_joint_action
from .policies import compute_blue_opposition, create_red_policy
from .runner import _build_action_problem, _jsonable, _reference_for_time
from .types import CraftState, CraftStatus, ScenarioSpec, load_scenario


RED_IDS = tuple(f"R{i:02d}" for i in range(1, 11))
BLUE_IDS = tuple([*(f"B{i:02d}" for i in range(1, 8)), "H01", "H02", "H03"])
ALL_IDS = RED_IDS + BLUE_IDS
SCENE_IDS = {
    "A": (RED_IDS[:4], BLUE_IDS[:3], "H01"),
    "B": (RED_IDS[4:7], BLUE_IDS[3:5], "H02"),
    "C": (RED_IDS[7:10], BLUE_IDS[5:7], "H03"),
}
SCENE_FILES = {
    "A": "three_scene_a_confront_4v3.json",
    "B": "three_scene_b_nominal_hold_3v2.json",
    "C": "three_scene_c_pursuit_escape_3v2.json",
}
SCENE_CODE = {"A": 1, "B": 2, "C": 3}
ROLE_CODE = {"red_attacker": 0, "blue_defender": 1, "blue_hvt": 2}
STATUS_CODE = {status: (1 if status is CraftStatus.ACTIVE else
                       2 if status is CraftStatus.CAPTURED else 0) for status in CraftStatus}
INVALID_DISTANCE_M = 1.0e12


@dataclass(frozen=True)
class MidtermConfig:
    dt_s: float = 10.0
    r_app_m: float = 120.0
    r_cap_m: float = 25.0
    blue_intercept_quota: int = 2
    t_max_s: float = 3600.0
    invalid_distance_m: float = INVALID_DISTANCE_M
    disturbance_dv_sigma_mps: float = 0.0
    blue_target_selection: str = "legacy_round_robin"

    def validate(self) -> None:
        if self.blue_target_selection not in ("legacy_round_robin", "midterm_threat_v1"):
            raise ValueError("unsupported blue_target_selection")
        if (self.dt_s <= 0 or self.r_app_m <= 0 or self.r_cap_m <= 0
                or self.t_max_s <= 0 or self.blue_intercept_quota < 0
                or self.invalid_distance_m <= self.r_app_m
                or self.disturbance_dv_sigma_mps < 0):
            raise ValueError("invalid midterm time, event radius, quota or sentinel")


@dataclass(frozen=True)
class MidtermFrame:
    frame_id: int
    time_s: float
    X: np.ndarray
    D_red: np.ndarray
    D_blue: np.ndarray
    same_scene_mask: np.ndarray
    active_mask: np.ndarray
    capture_quota_left: int
    schema_version: str = "1.0"
    dt_s: float = 10.0
    hvt_captured: tuple[bool, bool, bool] = (False, False, False)
    config: Mapping[str, Any] = field(default_factory=dict)

    def validate(self, config: MidtermConfig) -> None:
        if self.schema_version != "1.0" or self.dt_s != config.dt_s:
            raise ValueError("unsupported schema_version or dt_s")
        if not isinstance(self.frame_id, int) or self.frame_id < 0:
            raise ValueError("frame_id must be a nonnegative integer")
        if not np.isclose(self.time_s, self.frame_id * config.dt_s, atol=1e-8):
            raise ValueError("frame_id and physical time disagree")
        for name, array, shape in (("X", self.X, (20, 11)),
                                   ("D_red", self.D_red, (10, 10)),
                                   ("D_blue", self.D_blue, (10, 10)),
                                   ("same_scene_mask", self.same_scene_mask, (10, 10)),
                                   ("active_mask", self.active_mask, (20,))):
            if np.asarray(array).shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
        if not all(np.isfinite(np.asarray(a, dtype=float)).all()
                   for a in (self.X, self.D_red, self.D_blue)):
            raise ValueError("frame contains non-finite state or distance")
        if not np.array_equal(self.D_red, self.D_blue.T):
            raise ValueError("D_red and D_blue must be transposes")
        if not np.all(self.D_red[~self.same_scene_mask] == config.invalid_distance_m):
            raise ValueError("cross-scene distance sentinel mismatch")
        expected_mask = np.array([
            [next(k for k, ids in SCENE_IDS.items() if rid in ids[0])
             == next(k for k, ids in SCENE_IDS.items() if bid in (*ids[1], ids[2]))
             for bid in BLUE_IDS] for rid in RED_IDS], dtype=bool)
        if not np.array_equal(self.same_scene_mask, expected_mask):
            raise ValueError("same_scene_mask does not match fixed row order")
        expected_scene = [next(SCENE_CODE[k] for k, ids in SCENE_IDS.items()
                               if cid in (*ids[0], *ids[1], ids[2])) for cid in ALL_IDS]
        expected_role = [ROLE_CODE["red_attacker"]] * 10 + [ROLE_CODE["blue_defender"]] * 7 + [ROLE_CODE["blue_hvt"]] * 3
        if not np.array_equal(self.X[:, 10], expected_scene) or not np.array_equal(self.X[:, 9], expected_role):
            raise ValueError("X role/scene codes do not match fixed ID rows")
        distances = np.linalg.norm(self.X[:10, None, :3] - self.X[None, 10:, :3], axis=2)
        if not np.allclose(self.D_red[self.same_scene_mask], distances[self.same_scene_mask], atol=1e-8):
            raise ValueError("within-scene distances disagree with X")
        if not np.isin(self.X[:, 8], [0, 1, 2]).all() or np.any(self.X[:17, 8] == 2):
            raise ValueError("invalid public status code")
        if tuple(self.X[17:, 8] == 2) != tuple(self.hvt_captured):
            raise ValueError("hvt_captured disagrees with X")
        if np.any(self.active_mask & (self.X[:, 8] != 1)):
            raise ValueError("invalid object marked active")
        if np.any(self.X[:, 6:8] < 0):
            raise ValueError("negative fuel or pulse cap")
        if self.capture_quota_left < 0 or self.capture_quota_left > config.blue_intercept_quota:
            raise ValueError("negative blue capture quota")


@dataclass(frozen=True)
class RedFrameOutput:
    frame_id: int
    U_red: np.ndarray
    assignments: dict[str, str]
    strategies: dict[str, str]
    diagnostics: dict[str, Any]
    A_red: np.ndarray | None = None

    def validate(self, frame: MidtermFrame) -> None:
        if self.frame_id != frame.frame_id:
            raise ValueError("red output belongs to a different frame")
        if np.asarray(self.U_red).shape != (10, 3) or not np.isfinite(self.U_red).all():
            raise ValueError("U_red must be finite 10x3")
        if np.any(np.asarray(self.U_red)[~frame.active_mask[:10]] != 0):
            raise ValueError("inactive red command must be zero")
        matrix = np.zeros((10, 3))
        for rid, hid in self.assignments.items():
            if rid not in RED_IDS or hid not in ALL_IDS[17:]:
                raise ValueError("unknown assignment ID")
            i, j = RED_IDS.index(rid), ALL_IDS[17:].index(hid)
            if frame.X[i, 10] != frame.X[17 + j, 10]:
                raise ValueError("cross-scene assignment")
            if not frame.active_mask[i] or frame.X[17 + j, 8] != 1:
                raise ValueError("inactive assignment")
            matrix[i, j] = 1
        if self.A_red is not None and (np.shape(self.A_red) != (10, 3)
                                      or not np.array_equal(matrix, self.A_red)):
            raise ValueError("A_red must be the finite 10x3 assignment matrix")


@dataclass
class _Scene:
    key: str
    spec: ScenarioSpec
    craft: dict[str, CraftState]
    policy: Any
    done: bool = False
    outcome: str = "running"
    history: list[dict[str, Any]] = field(default_factory=list)

    def snapshot(self, frame_id: int, time_s: float) -> dict[str, Any]:
        return {"step": frame_id, "time": time_s, "spacecraft": {
            cid: {"team": c.team, "role": c.role.value, "is_hvt": c.is_hvt,
                  "pos": c.position.copy(), "vel": c.velocity.copy(),
                  "fuel": float(c.fuel), "status": c.status.value}
            for cid, c in self.craft.items()}}


class MidtermThreeSceneRunner:
    """Fixed-ID 10+10 interface; only the red adapter is this module's output."""

    def __init__(self, *, strategy: str = "single_target_focus", seed: int = 101,
                 config: MidtermConfig | None = None,
                 strategy_parameters: Mapping[str, Any] | None = None):
        self.config = config or MidtermConfig()
        self.config.validate()
        self.seed = int(seed)
        self.strategy = str(strategy)
        self.frame_id = 0
        self.capture_quota_left = self.config.blue_intercept_quota
        self.events: list[dict[str, Any]] = []
        self.decisions: list[dict[str, Any]] = []
        self.scenes: dict[str, _Scene] = {}
        self.action_memory: dict[str, Any] = {}
        self.blue_target_history: dict[str, str] = {}
        scenario_dir = Path(__file__).resolve().parents[1] / "scenarios"
        for key, filename in SCENE_FILES.items():
            raw = load_scenario(scenario_dir / filename)
            red, blue, hvt = SCENE_IDS[key]
            if len(raw.attackers) != len(red) or len(raw.defenders) != len(blue) or len(raw.hvts) != 1:
                raise ValueError(f"{key}: scenario composition differs from fixed frame contract")
            attackers = tuple(replace(c, craft_id=cid) for c, cid in zip(raw.attackers, red))
            defenders = tuple(replace(c, craft_id=cid) for c, cid in zip(raw.defenders, blue))
            target = replace(raw.hvt, craft_id=hvt)
            spec = replace(raw, seed=self.seed, attackers=attackers, defenders=defenders,
                           hvt=target, hvts=(target,), behavior_strategy=self.strategy,
                           strategy_parameters=dict(strategy_parameters or {}),
                           blue_target_selection=self.config.blue_target_selection,
                           limits=replace(raw.limits, capture_radius=self.config.r_app_m,
                                          intercept_radius=self.config.r_cap_m))
            craft = {c.craft_id: RedOffenseEnv._state_from_config(c)
                     for c in (*attackers, *defenders, target)}
            policy = create_red_policy(spec)
            if callable(getattr(policy, "reset", None)):
                policy.reset()
            self.scenes[key] = _Scene(key, spec, craft, policy)
        self.dynamics = CWDynamics(np.sqrt(DEFAULT_MU / DEFAULT_REF_A ** 3))
        self._assert_no_initial_event()
        for scene in self.scenes.values():
            scene.history.append(scene.snapshot(0, 0.0))

    def _assert_no_initial_event(self) -> None:
        for scene in self.scenes.values():
            red, blue, hvt = SCENE_IDS[scene.key]
            for rid in red:
                if np.linalg.norm(scene.craft[rid].position - scene.craft[hvt].position) <= self.config.r_app_m:
                    raise ValueError("initial HVT capture event; revise initial geometry")
                for bid in blue:
                    if np.linalg.norm(scene.craft[rid].position - scene.craft[bid].position) <= self.config.r_cap_m:
                        raise ValueError("initial blue interception event; revise initial geometry")

    def frame(self) -> MidtermFrame:
        X = np.zeros((20, 11), dtype=np.float64)
        active = np.zeros(20, dtype=bool)
        for i, cid in enumerate(ALL_IDS):
            key = next(key for key, ids in SCENE_IDS.items() if cid in (*ids[0], *ids[1], ids[2]))
            scene = self.scenes[key]
            c = scene.craft[cid]
            X[i, :3], X[i, 3:6] = c.position, c.velocity
            X[i, 6:] = (c.fuel, scene.spec.limits.max_impulse,
                        (2 if c.status is CraftStatus.CAPTURED else
                         1 if self._effective(c) else 0),
                        ROLE_CODE[c.role.value], SCENE_CODE[key])
            active[i] = self._effective(c) and not scene.done
        mask = np.zeros((10, 10), dtype=bool)
        D = np.full((10, 10), self.config.invalid_distance_m, dtype=np.float64)
        for i, rid in enumerate(RED_IDS):
            for j, bid in enumerate(BLUE_IDS):
                if X[i, 10] == X[10 + j, 10]:
                    mask[i, j] = True
                    D[i, j] = np.linalg.norm(X[i, :3] - X[10 + j, :3])
        frame = MidtermFrame(self.frame_id, self.frame_id * self.config.dt_s,
                             X, D, D.T.copy(), mask, active, self.capture_quota_left,
                             dt_s=self.config.dt_s, hvt_captured=tuple(X[17:, 8] == 2),
                             config=asdict(self.config))
        frame.validate(self.config)
        return frame

    def _policy_input(self, frame: MidtermFrame, key: str):
        scene = self.scenes[key]
        red, blue, hvt = SCENE_IDS[key]
        def entry(cid: str) -> dict[str, Any]:
            i = ALL_IDS.index(cid)
            row = frame.X[i]
            role = "red_attacker" if i < 10 else "blue_defender" if i < 17 else "blue_hvt"
            status = ("captured" if row[8] == 2 else "active" if row[8] == 1
                      and frame.active_mask[i] else "intercepted")
            return {"team": "red" if i < 10 else "blue", "role": role, "is_hvt": i >= 17,
                    "pos": row[:3].copy(), "vel": row[3:6].copy(),
                    "fuel": float(row[6]), "status": status,
                    "value": 1.0, "resource_demand": 1.0}
        obs = {"red": {cid: entry(cid) for cid in red},
               "blue": {cid: entry(cid) for cid in (*blue, hvt)},
               "hvt_id": hvt, "step": frame.frame_id, "time": frame.time_s}
        return parse_policy_input(
            obs, behavior=scene.spec.behavior, dt=self.config.dt_s,
            mean_motion=self.dynamics.n, max_impulse=scene.spec.limits.max_impulse,
            capture_radius=self.config.r_app_m,
            safety_distance=scene.spec.limits.safety_distance,
            periodic_reference=_reference_for_time(scene.spec, frame.time_s),
            execution_limits={"max_accel": scene.spec.limits.max_accel,
                              "max_range": scene.spec.limits.max_range,
                              "integration_step_s": scene.spec.dt_integ},
        )

    def red_adapter(self, frame: MidtermFrame) -> tuple[RedFrameOutput, dict[str, tuple[Any, RedPolicyOutput, dict, dict]]]:
        frame.validate(self.config)
        if frame.frame_id != self.frame_id:
            raise ValueError("stale or future frame rejected")
        U = np.zeros((10, 3), dtype=np.float64)
        assignments: dict[str, str] = {}
        strategies: dict[str, str] = {}
        diagnostics: dict[str, Any] = {}
        local: dict[str, tuple[Any, RedPolicyOutput, dict, dict]] = {}
        for key, scene in self.scenes.items():
            if not any(frame.active_mask[RED_IDS.index(cid)] for cid in SCENE_IDS[key][0]):
                continue
            inp = self._policy_input(frame, key)
            blue_dv, blue_meta, _ = compute_blue_opposition(inp, scene.spec)
            output = scene.policy.compute(inp)
            for cid in SCENE_IDS[key][0]:
                if not frame.active_mask[RED_IDS.index(cid)]:
                    continue
                U[RED_IDS.index(cid)] = np.asarray(output.actions_dv.get(cid, np.zeros(3)), dtype=float)
                if cid in output.assignments and frame.X[ALL_IDS.index(output.assignments[cid]), 8] == 1:
                    assignments[cid] = output.assignments[cid]
                strategies[cid] = self.strategy
            diagnostics[key] = {"behavior_labels": output.behavior_labels,
                                "red_meta": output.meta, "blue_meta": blue_meta}
            local[key] = (inp, output, blue_dv, blue_meta)
        A = np.zeros((10, 3))
        for cid, target in assignments.items():
            A[RED_IDS.index(cid), ALL_IDS[17:].index(target)] = 1
        result = RedFrameOutput(frame.frame_id, U, assignments, strategies, diagnostics, A)
        result.validate(frame)
        return result, local

    @staticmethod
    def _effective(craft: CraftState) -> bool:
        return (craft.status is CraftStatus.ACTIVE and
                (craft.is_hvt or craft.fuel > 1e-12)) or (
                craft.is_hvt and craft.status is CraftStatus.FUEL_DEPLETED)

    def terminal_reason(self) -> str | None:
        if all(s.craft[SCENE_IDS[k][2]].status is CraftStatus.CAPTURED
               for k, s in self.scenes.items()):
            return "all_hvt_captured"
        if not any(self._effective(s.craft[cid]) for k, s in self.scenes.items()
                   for cid in SCENE_IDS[k][0]):
            return "all_red_inactive"
        if self.frame_id * self.config.dt_s >= self.config.t_max_s:
            return "time_reached"
        return None

    def step(self, *, backend: str = "rule", joint: bool = False,
             solver_config: ActionLayerConfig | None = None,
             joint_graph: str = "chain") -> dict[str, Any]:
        if self.terminal_reason() is not None:
            raise RuntimeError("midterm run has reached its terminal state")
        if backend not in {"rule", "open_loop", "admm_closed_loop"} or (joint and backend == "rule"):
            raise ValueError("joint validation requires open_loop or admm_closed_loop")
        if joint_graph not in {"chain", "complete"}:
            raise ValueError("joint_graph must be chain or complete")
        frame = self.frame()
        red_out, locals_ = self.red_adapter(frame)
        # Bookkeeping belongs to execution, not the frame-only policy adapter.
        for _, (_, _, _, blue_meta) in locals_.items():
            for cid, meta in blue_meta.items():
                if "target_selection" in meta:
                    previous = self.blue_target_history.get(cid)
                    current = meta.get("target_id")
                    meta["previous_target_id"] = previous
                    meta["target_switch_reason"] = ("initial_selection" if previous is None else
                        "unchanged" if previous == current else "active_set_or_threat_order_changed")
                    self.blue_target_history[cid] = current
        commanded: dict[str, np.ndarray] = {}
        diagnostics: dict[str, Any] = {}
        for key, (inp, output, blue_rules, blue_meta) in locals_.items():
            scene = self.scenes[key]
            red_commands = {cid: red_out.U_red[RED_IDS.index(cid)].copy()
                            for cid in SCENE_IDS[key][0]}
            blue_commands = dict(blue_rules)
            if backend != "rule":
                cfg = solver_config or ActionLayerConfig(
                    backend=backend, joint_nash_validation_mode=joint,
                    horizon=2, open_loop_horizon=2, control_effort_w=0.5,
                    enable_exact_coupled_gne=backend == "admm_closed_loop",
                    enable_distributed_coupled_gne=backend == "admm_closed_loop",
                    coupled_gne_admm_formulation="state_control")
                if cfg.backend != backend or bool(cfg.joint_nash_validation_mode) != joint:
                    raise ValueError("solver mode/config mismatch")
                if joint and backend == "admm_closed_loop" and joint_graph == "complete":
                    red, blue, hvt = SCENE_IDS[key]
                    cfg = replace(cfg, coupled_gne_communication_edges=tuple(
                        combinations((*red, *blue, hvt), 2)))
                env = RedOffenseEnv(scene.spec)
                problem = _build_action_problem(inp, output, blue_rules, env, scene.spec,
                                                cfg, blue_meta, pulse_execution=True)
                problem = replace(problem, safety_distance=0.0, opponent_clearance=0.0,
                                  max_range=1.0e12)
                from .midterm_action import MidtermActionMemory
                memory = self.action_memory.setdefault(key, MidtermActionMemory())
                try:
                    actions, diagnostics[key] = memory.command(problem, cfg, backend,
                        frame.frame_id, joint=joint,
                        refresh_on_blue_change=self.config.blue_target_selection == 'midterm_threat_v1')
                    red_commands = {cid: actions.get(cid, np.zeros(3)) for cid in SCENE_IDS[key][0]}
                    if joint and not diagnostics[key].get("rule_takeover", False):
                        blue_commands = {cid: actions.get(cid, np.zeros(3))
                                         for cid in (*SCENE_IDS[key][1], SCENE_IDS[key][2])}
                except Exception as exc:
                    memory.invalidate()
                    diagnostics[key] = {"joint_execution": False, "converged": False,
                        "replanned": True, "solve_frame_id": frame.frame_id, "plan_stage": 0,
                        "optimality_certificate_applies_to_executed": False,
                        "rule_takeover": True, "failure_reason": f"{type(exc).__name__}: {exc}"}
            commanded.update(red_commands)
            commanded.update(blue_commands)
        executed: dict[str, np.ndarray] = {}
        disturbance = np.random.default_rng(self.seed * 1000003 + self.frame_id).normal(
            0.0, self.config.disturbance_dv_sigma_mps, (20, 3))
        fuel_before = {cid: self.scenes[key].craft[cid].fuel
                       for key in self.scenes for cid in self.scenes[key].craft}
        for key, scene in self.scenes.items():
            if scene.done:
                for cid in scene.craft:
                    executed[cid] = np.zeros(3)
                continue
            for cid, craft in scene.craft.items():
                u = clip_delta_v(commanded.get(cid, np.zeros(3)), craft.fuel,
                                 scene.spec.limits.max_impulse) if craft.can_thrust() else np.zeros(3)
                if not np.isfinite(u).all():
                    raise RuntimeError("non-finite executed pulse")
                craft.fuel = max(0.0, craft.fuel - float(np.linalg.norm(u)))
                x = np.r_[craft.position, craft.velocity]
                x[3:6] += u
                # External process disturbance is paired by seed, frame and
                # fixed ID row; it consumes no fuel and is never a command.
                x[3:6] += disturbance[ALL_IDS.index(cid)]
                next_x = self.dynamics.propagate(x, np.zeros(3), self.config.dt_s,
                                                 scene.spec.dt_integ)
                craft.position, craft.velocity = next_x[:3].copy(), next_x[3:].copy()
                executed[cid] = u.copy()
                if np.linalg.norm(u - commanded.get(cid, np.zeros(3))) > 1e-9:
                    self.events.append({"frame_id": frame.frame_id + 1,
                        "time_s": frame.time_s + self.config.dt_s, "type": "pulse_clipped",
                        "scene": key, "ids": [cid], "requested": commanded.get(cid, np.zeros(3)),
                        "executed": u.copy()})
                if craft.status is CraftStatus.ACTIVE and craft.fuel <= 1e-12:
                    craft.status = CraftStatus.FUEL_DEPLETED
                    self.events.append({"frame_id": frame.frame_id + 1, "time_s": frame.time_s + self.config.dt_s,
                                        "type": "fuel_depleted", "scene": key, "ids": [cid]})
        self.frame_id += 1
        now = self.frame_id * self.config.dt_s
        # Resolve all three scenes' blue contacts in global distance order.
        contacts = sorted((float(np.linalg.norm(scene.craft[r].position - scene.craft[b].position)),
                           key, r, b)
                          for key, scene in self.scenes.items() if not scene.done
                          for r in SCENE_IDS[key][0] for b in SCENE_IDS[key][1]
                          if self._effective(scene.craft[r]) and self._effective(scene.craft[b]))
        for distance, key, rid, bid in contacts:
            if distance > self.config.r_cap_m or self.capture_quota_left == 0:
                break
            scene = self.scenes[key]
            if not self._effective(scene.craft[rid]):
                continue
            scene.craft[rid].status = CraftStatus.INTERCEPTED
            self.capture_quota_left -= 1
            self.events.append({"frame_id": self.frame_id, "time_s": now,
                                "type": "blue_intercept", "scene": key,
                                "ids": [bid, rid], "distance_m": distance,
                                "quota_left": self.capture_quota_left})
        # Only surviving reds can capture their own scene's HVT.
        for key, scene in self.scenes.items():
            if scene.done:
                continue
            red, blue, hvt = SCENE_IDS[key]
            if self._effective(scene.craft[hvt]):
                candidates = sorted((float(np.linalg.norm(scene.craft[r].position - scene.craft[hvt].position)), r)
                                    for r in red if self._effective(scene.craft[r]))
                if candidates and candidates[0][0] <= self.config.r_app_m:
                    distance, rid = candidates[0]
                    scene.craft[hvt].status = CraftStatus.CAPTURED
                    scene.done, scene.outcome = True, "hvt_captured"
                    self.events.append({"frame_id": self.frame_id, "time_s": now,
                                        "type": "hvt_captured", "scene": key,
                                        "ids": [rid, hvt], "distance_m": distance})
            if not scene.done:
                if not any(self._effective(scene.craft[r]) for r in red):
                    scene.done, scene.outcome = True, "all_red_inactive"
            scene.history.append(scene.snapshot(self.frame_id, now))
        for scene in self.scenes.values():
            if scene.done and (not scene.history or scene.history[-1]["step"] != self.frame_id):
                scene.history.append(scene.snapshot(self.frame_id, now))
        mismatch = {cid: float(np.linalg.norm(executed[cid] - commanded.get(cid, np.zeros(3))))
                    for cid in executed}
        for key, diag in diagnostics.items():
            red, blue, hvt = SCENE_IDS[key]
            if max((mismatch[cid] for cid in (*red, *blue, hvt)), default=0.0) > 1e-9:
                diag["optimality_certificate_applies_to_executed"] = False
                diag["execution_pulse_changed"] = True
                self.action_memory[key].invalidate()
        for event in self.events:
            if "event_type" not in event:
                ids = event.get("ids", [])
                event.update(event_type=event["type"], actor_id=ids[0] if ids else None,
                             target_id=ids[1] if len(ids) > 1 else None,
                             detail={k: v for k, v in event.items()
                                     if k not in {"frame_id", "time_s", "type", "ids"}})
        public_u = np.array([commanded.get(cid, np.zeros(3)) for cid in RED_IDS])
        RedFrameOutput(frame.frame_id, public_u, red_out.assignments, red_out.strategies,
                       diagnostics, red_out.A_red).validate(frame)
        decision = {"frame_id": frame.frame_id, "time_s": frame.time_s,
                    "input_X": frame.X.copy(), "input_D_red": frame.D_red.copy(),
                    "input_D_blue": frame.D_blue.copy(),
                    "same_scene_mask": frame.same_scene_mask.copy(),
                    "active_mask": frame.active_mask.copy(),
                    "schema_version": frame.schema_version, "dt_s": frame.dt_s,
                    "hvt_captured": frame.hvt_captured, "config": frame.config,
                    "U_red": public_u, "A_red": red_out.A_red,
                    "rule_candidate_U_red": red_out.U_red.copy(), "assignments": red_out.assignments,
                    "strategies": red_out.strategies, "behavior_diagnostics": red_out.diagnostics,
                    "commanded_pulse": {cid: u.copy() for cid, u in commanded.items()},
                    "executed_pulse": executed, "fuel_before": fuel_before,
                    "external_disturbance_dv": {cid: disturbance[ALL_IDS.index(cid)].copy()
                                                for cid in executed},
                    "fuel_after": {cid: self.scenes[key].craft[cid].fuel
                                   for key in self.scenes for cid in self.scenes[key].craft},
                    "solver_diagnostics": diagnostics,
                    "events": [event for event in self.events if event["frame_id"] == self.frame_id],
                    "capture_quota_left": self.capture_quota_left}
        self.decisions.append(decision)
        return _jsonable(decision)

    def run(self, *, backend: str = "rule", joint: bool = False,
            solver_config: ActionLayerConfig | None = None,
            joint_graph: str = "chain") -> dict[str, Any]:
        while self.terminal_reason() is None:
            self.step(backend=backend, joint=joint, solver_config=solver_config,
                      joint_graph=joint_graph)
        time_reached = self.frame_id * self.config.dt_s >= self.config.t_max_s
        outcomes = {key: scene.outcome if scene.done else "blue_defense_success"
                    for key, scene in self.scenes.items()}
        return _jsonable({"seed": self.seed, "strategy": self.strategy,
                          "backend": backend, "joint": joint,
                          "joint_graph": joint_graph,
                          "frame_id": self.frame_id, "time_s": self.frame_id * self.config.dt_s,
                          "time_reached": time_reached, "scene_outcomes": outcomes,
                          "terminal_reason": self.terminal_reason(),
                          "global_result": "red_success" if self.terminal_reason() == "all_hvt_captured"
                              else "blue_defense_success",
                          "hvt_captured_count": sum(s.outcome == "hvt_captured" for s in self.scenes.values()),
                          "capture_quota_left": self.capture_quota_left,
                          "events": self.events, "decisions": self.decisions,
                          "scene_histories": {key: scene.history for key, scene in self.scenes.items()}})
