"""Fuel/time transfer costs with CW and two-body backends (contract A1/A2).

Coordinate frame: LVLH relative to a circular chief (n = mean motion).
Units: position m, velocity m/s, Δv m/s, time s.

CW backend: discrete double-integrator / Clohessy–Wiltshire linear matrices.
Two-body backend: impulsive Δv then RK4 coast under Kepler gravity
(``dynamics.twobody.propagate_relative_twobody``).

A candidate arrival time is **infeasible** when terminal position/velocity
tolerances cannot be met under the fuel budget without clipping Δv into a
false feasibility claim.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from .types import AgentSpec, HVTSpec, TaskLayerConfig

DynamicsBackend = Literal["cw", "twobody"]
SelectionMode = Literal["min_fuel", "min_time", "fuel_time_tradeoff"]


@dataclass
class TransferCandidate:
    """One candidate arrival epoch evaluation."""

    arrival_time_sec: float
    fuel_mps: float
    dv_sequence: np.ndarray  # (n_pulses, 3)
    terminal_pos_error_m: float
    terminal_vel_error_mps: float
    feasible: bool
    infeasible_reason: str = ""
    dynamics_backend: str = "cw"
    coast_steps: int = 0


@dataclass
class TransferPlan:
    """Selected transfer (backward compatible + A2 diagnostics)."""

    fuel_mps: float
    time_sec: float
    dv: np.ndarray
    coast_steps: int
    feasible: bool = True
    infeasible_reason: str = ""
    terminal_pos_error_m: float = 0.0
    terminal_vel_error_mps: float = 0.0
    selection_mode: str = "fuel_time_tradeoff"
    dynamics_backend: str = "cw"
    candidates: List[TransferCandidate] = field(default_factory=list)
    dv_sequence: Optional[np.ndarray] = None


def _mean_motion(cfg: TaskLayerConfig) -> float:
    return float(getattr(cfg, "mean_motion", 0.001108))


def _lin_matrices(dt: float) -> Tuple[np.ndarray, np.ndarray]:
    a = np.eye(6, dtype=np.float64)
    a[0:3, 3:6] = np.eye(3) * dt
    b = np.zeros((6, 3), dtype=np.float64)
    b[0:3, :] = np.eye(3) * dt
    b[3:6, :] = np.eye(3)
    return a, b


def _cw_stm(n: float, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    """Clohessy–Wiltshire state transition and impulse map (LVLH)."""
    nt = float(n) * float(dt)
    c, s = np.cos(nt), np.sin(nt)
    phi = np.eye(6, dtype=np.float64)
    # Position-velocity block (standard CW).
    phi[0, 0] = 4.0 - 3.0 * c
    phi[0, 3] = s / n
    phi[0, 4] = 2.0 * (1.0 - c) / n
    phi[1, 0] = 6.0 * (s - nt)
    phi[1, 1] = 1.0
    phi[1, 3] = -2.0 * (1.0 - c) / n
    phi[1, 4] = 4.0 * s / n - 3.0 * dt
    phi[2, 2] = c
    phi[2, 5] = s / n
    phi[3, 0] = 3.0 * n * s
    phi[3, 3] = c
    phi[3, 4] = 2.0 * s
    phi[4, 0] = -6.0 * n * (1.0 - c)
    phi[4, 3] = -2.0 * s
    phi[4, 4] = 4.0 * c - 3.0
    phi[5, 2] = -n * s
    phi[5, 5] = c
    # Impulse at t=0: Δv adds to velocity then free response over dt.
    b = np.zeros((6, 3), dtype=np.float64)
    b[:, :] = phi[:, 3:6]
    return phi, b


def _step_cw(state: np.ndarray, dt: float, n: float) -> np.ndarray:
    phi, _ = _cw_stm(n, dt)
    return phi @ np.asarray(state, dtype=np.float64).reshape(6)


def _perturbation(cfg):
    from orbital_game.dynamics.perturbations import PerturbationConfig
    return PerturbationConfig(model=cfg.perturbation_model,j2_scale=cfg.perturbation_j2_scale,
        j2=cfg.perturbation_j2_coefficient,earth_radius_m=cfg.perturbation_earth_radius_m,
        drag_accel_mps2=cfg.perturbation_drag_accel_mps2,epoch_seconds=cfg.epoch_time_s,**cfg.celestial_parameters)


def _step_twobody(state: np.ndarray, dt: float, n: float, cfg: TaskLayerConfig) -> np.ndarray:
    from orbital_game.dynamics.twobody import step_relative_twobody

    # Single coast of duration ``dt`` (not a chain of unit steps).
    return step_relative_twobody(
        state,
        np.zeros(3, dtype=np.float64),
        dt=float(dt),
        n_mean=float(n),
        step_index=0,
        perturbation=_perturbation(cfg),
    )


def propagate_target(
    hvt: HVTSpec,
    t_sec: float,
    *,
    cfg: TaskLayerConfig,
    backend: DynamicsBackend,
) -> np.ndarray:
    """Propagate HVT state to time ``t_sec`` (moving target — A2)."""
    n = _mean_motion(cfg)
    dt = float(cfg.dt)
    x = np.concatenate([hvt.position, hvt.velocity]).astype(np.float64)
    t_sec = float(t_sec)
    if t_sec <= 1e-15:
        return x
    if backend == "twobody":
        # Exact-duration coast (total time == t_sec).
        return _step_twobody(x, t_sec, n, cfg)
    steps = max(0, int(np.floor(t_sec / max(dt, 1e-9) + 1e-12)))
    for _ in range(steps):
        x = _step_cw(x, dt, n)
    rem = t_sec - float(steps) * dt
    if rem < -1e-12:
        raise RuntimeError(f"propagate_target residual negative: t={t_sec} steps={steps} dt={dt}")
    if rem > 1e-12:
        x = _step_cw(x, rem, n)
    return x


def _solve_two_impulse(
    x0: np.ndarray,
    x_des: np.ndarray,
    t_sec: float,
    *,
    max_dv: float,
    cfg: TaskLayerConfig,
    backend: DynamicsBackend,
) -> TransferCandidate:
    """Two-impulse transfer at t=0 and t=T to match pos+vel (discrete)."""
    n = _mean_motion(cfg)
    dt = float(cfg.dt)
    t_sec = max(float(t_sec), dt)
    pos_tol = float(getattr(cfg, "terminal_pos_tol_m", 50.0))
    vel_tol = float(getattr(cfg, "terminal_vel_tol_mps", 0.5))

    if backend == "cw":
        phi, _ = _cw_stm(n, t_sec)
        # Free response then apply terminal Δv conceptually:
        # x_des = Phi x0 + Phi[:,3:6] dv0  + [0; dv_f] after coast... 
        # Use: mid-point: dv0 to correct then coast, dv_f to match velocity.
        # Solve for dv0 from position matching: Phi_rv dv0 = x_des[:3] - Phi_rr x0[:3] - Phi_rv x0[3:]
        # Actually x+(T) = Phi @ (x0 + [0,dv0]) then + [0,dv_f]
        phi_rr = phi[0:3, 0:3]
        phi_rv = phi[0:3, 3:6]
        phi_vr = phi[3:6, 0:3]
        phi_vv = phi[3:6, 3:6]
        rhs_pos = x_des[:3] - phi_rr @ x0[:3] - phi_rv @ x0[3:]
        dv0, *_ = np.linalg.lstsq(phi_rv, rhs_pos, rcond=None)
        dv0 = np.asarray(dv0, dtype=np.float64).reshape(3)
        # Predicted velocity before terminal burn:
        v_minus = phi_vr @ x0[:3] + phi_vv @ (x0[3:] + dv0)
        dv_f = x_des[3:] - v_minus
        fuel = float(np.linalg.norm(dv0) + np.linalg.norm(dv_f))
        # Simulate without clipping to check feasibility.
        x1 = phi @ np.concatenate([x0[:3], x0[3:] + dv0])
        x1 = x1.copy()
        x1[3:] = x1[3:] + dv_f
        pos_err = float(np.linalg.norm(x1[:3] - x_des[:3]))
        vel_err = float(np.linalg.norm(x1[3:] - x_des[3:]))
        seq = np.vstack([dv0, dv_f])
    else:
        # Two-body: Gauss–Newton on a single coast of duration t_sec after Δv0.
        from orbital_game.dynamics.twobody import step_relative_twobody

        def terminal(dv0: np.ndarray) -> np.ndarray:
            x = np.asarray(x0, dtype=np.float64).reshape(6).copy()
            x[3:] = x[3:] + np.asarray(dv0, dtype=np.float64).reshape(3)
            return step_relative_twobody(
                x,
                np.zeros(3, dtype=np.float64),
                dt=float(t_sec),
                n_mean=float(n),
                step_index=0,
                perturbation=_perturbation(cfg),
            )

        dv0 = np.zeros(3, dtype=np.float64)
        for _ in range(3):
            xt = terminal(dv0)
            err = x_des[:3] - xt[:3]
            if float(np.linalg.norm(err)) < pos_tol * 0.1:
                break
            jac = np.zeros((3, 3), dtype=np.float64)
            eps = 1e-4
            for j in range(3):
                d = np.zeros(3)
                d[j] = eps
                jac[:, j] = (terminal(dv0 + d)[:3] - xt[:3]) / eps
            step, *_ = np.linalg.lstsq(jac, err, rcond=None)
            dv0 = dv0 + step
        xt = terminal(dv0)
        dv_f = x_des[3:] - xt[3:]
        xt2 = xt.copy()
        xt2[3:] = xt2[3:] + dv_f
        fuel = float(np.linalg.norm(dv0) + np.linalg.norm(dv_f))
        pos_err = float(np.linalg.norm(xt2[:3] - x_des[:3]))
        vel_err = float(np.linalg.norm(xt2[3:] - x_des[3:]))
        seq = np.vstack([dv0, dv_f])

    feasible = True
    reason = ""
    if fuel > max_dv + 1e-9:
        feasible = False
        reason = "fuel_budget_exceeded"
    if pos_err > pos_tol:
        feasible = False
        reason = (reason + "|" if reason else "") + "terminal_pos_tol"
    if vel_err > vel_tol:
        feasible = False
        reason = (reason + "|" if reason else "") + "terminal_vel_tol"

    return TransferCandidate(
        arrival_time_sec=t_sec,
        fuel_mps=fuel if feasible else float(fuel),
        dv_sequence=seq,
        terminal_pos_error_m=pos_err,
        terminal_vel_error_mps=vel_err,
        feasible=feasible,
        infeasible_reason=reason,
        dynamics_backend=backend,
        coast_steps=max(0, int(round(t_sec / float(cfg.dt))) - 1),
    )


def evaluate_time_window(
    agent: AgentSpec,
    hvt: HVTSpec,
    *,
    cfg: Optional[TaskLayerConfig] = None,
    backend: Optional[DynamicsBackend] = None,
    selection: SelectionMode = "fuel_time_tradeoff",
) -> TransferPlan:
    """A2: scan arrival window with moving target + feasibility (no silent clip)."""
    cfg = cfg or TaskLayerConfig()
    backend = backend or str(getattr(cfg, "dynamics_backend", "cw"))  # type: ignore[assignment]
    if backend not in ("cw", "twobody"):
        backend = "cw"
    dt = float(cfg.dt)
    t_min = float(getattr(cfg, "transfer_t_min_sec", dt))
    t_max = float(getattr(cfg, "transfer_t_max_sec", dt * int(cfg.fuel_time_window_steps)))
    n_grid = int(getattr(cfg, "transfer_window_grid", max(2, int(cfg.fuel_time_window_steps))))
    max_dv = float(min(cfg.max_dv, max(agent.fuel, 0.0)))
    times = np.linspace(t_min, t_max, n_grid)

    candidates: List[TransferCandidate] = []
    for t in times:
        x_des = propagate_target(hvt, float(t), cfg=cfg, backend=backend)  # type: ignore[arg-type]
        x0 = np.concatenate([agent.position, agent.velocity])
        cand = _solve_two_impulse(
            x0, x_des, float(t), max_dv=max_dv, cfg=cfg, backend=backend  # type: ignore[arg-type]
        )
        candidates.append(cand)

    feasible = [c for c in candidates if c.feasible]
    w_time = float(cfg.fuel_time_weight)

    def score(c: TransferCandidate) -> float:
        if selection == "min_fuel":
            return c.fuel_mps
        if selection == "min_time":
            return c.arrival_time_sec
        return c.fuel_mps + w_time * c.arrival_time_sec

    if not feasible:
        # Report best-effort infeasible candidate (do NOT clip into feasibility).
        best = min(candidates, key=lambda c: c.fuel_mps + w_time * c.arrival_time_sec)
        return TransferPlan(
            fuel_mps=float(best.fuel_mps),
            time_sec=float(best.arrival_time_sec),
            dv=best.dv_sequence[0].copy() if len(best.dv_sequence) else np.zeros(3),
            coast_steps=best.coast_steps,
            feasible=False,
            infeasible_reason=best.infeasible_reason or "no_feasible_window",
            terminal_pos_error_m=best.terminal_pos_error_m,
            terminal_vel_error_mps=best.terminal_vel_error_mps,
            selection_mode=selection,
            dynamics_backend=str(backend),
            candidates=candidates,
            dv_sequence=best.dv_sequence,
        )

    best = min(feasible, key=score)
    return TransferPlan(
        fuel_mps=float(best.fuel_mps),
        time_sec=float(best.arrival_time_sec),
        dv=best.dv_sequence[0].copy(),
        coast_steps=best.coast_steps,
        feasible=True,
        infeasible_reason="",
        terminal_pos_error_m=best.terminal_pos_error_m,
        terminal_vel_error_mps=best.terminal_vel_error_mps,
        selection_mode=selection,
        dynamics_backend=str(backend),
        candidates=candidates,
        dv_sequence=best.dv_sequence,
    )


# ---- Backward-compatible wrappers used by auction ----

def min_fuel_single_pulse(
    state: np.ndarray,
    target_pos: np.ndarray,
    max_dv: float,
    *,
    dt: float = 10.0,
) -> Tuple[float, np.ndarray]:
    """Legacy CW single-pulse (kept for old call sites)."""
    a, b = _lin_matrices(dt)
    x = np.asarray(state, dtype=np.float64).reshape(6)
    target_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
    pos_free = (a @ x)[:3]
    residual = target_pos - pos_free
    dv, *_ = np.linalg.lstsq(b[0:3, :], residual, rcond=None)
    dv = np.asarray(dv, dtype=np.float64).reshape(3)
    mag = float(np.linalg.norm(dv))
    # Legacy clipped — not used by A2 window path.
    if mag > max_dv:
        dv = dv * (max_dv / mag)
        mag = max_dv
    return mag, dv


def scan_time_fuel_window(
    position: np.ndarray,
    velocity: np.ndarray,
    target_pos: np.ndarray,
    *,
    fuel: float = 100.0,
    cfg: Optional[TaskLayerConfig] = None,
    max_steps: Optional[int] = None,
    target_vel: Optional[np.ndarray] = None,
) -> TransferPlan:
    """Window scan; prefers HVT-aware evaluate_time_window when velocity given."""
    cfg = cfg or TaskLayerConfig()
    if max_steps is not None:
        cfg.fuel_time_window_steps = int(max_steps)
        cfg.transfer_t_max_sec = float(cfg.dt) * int(max_steps)
        cfg.transfer_window_grid = int(max_steps)
    agent = AgentSpec("tmp", position, velocity, fuel=fuel)
    hvt = HVTSpec(
        "tmp_h",
        target_pos,
        np.zeros(3) if target_vel is None else target_vel,
        value=1.0,
        resource_demand=1,
    )
    return evaluate_time_window(agent, hvt, cfg=cfg)


def agent_fuel_time_cost(
    agent: AgentSpec,
    target_pos: np.ndarray,
    *,
    cfg: Optional[TaskLayerConfig] = None,
    hvt: Optional[HVTSpec] = None,
) -> float:
    cfg = cfg or TaskLayerConfig()
    if hvt is None:
        hvt = HVTSpec("anon", target_pos, np.zeros(3))
    plan = evaluate_time_window(agent, hvt, cfg=cfg)
    if not plan.feasible:
        # Large penalty — do not pretend clipped fuel is OK.
        return float(1.0e6 + plan.fuel_mps + cfg.fuel_time_weight * plan.time_sec)
    return float(plan.fuel_mps + cfg.fuel_time_weight * plan.time_sec)


def coalition_fuel_time_cost(
    agents: Sequence[AgentSpec],
    members: Sequence[str],
    target_pos: np.ndarray,
    *,
    cfg: Optional[TaskLayerConfig] = None,
    hvt: Optional[HVTSpec] = None,
) -> Tuple[float, Dict[str, TransferPlan]]:
    cfg = cfg or TaskLayerConfig()
    by_id = {a.agent_id: a for a in agents if a.alive}
    if hvt is None:
        hvt = HVTSpec("anon", target_pos, np.zeros(3))
    plans: Dict[str, TransferPlan] = {}
    total = 0.0
    for aid in members:
        agent = by_id.get(aid)
        if agent is None:
            continue
        plan = evaluate_time_window(agent, hvt, cfg=cfg)
        plans[aid] = plan
        if plan.feasible:
            total += plan.fuel_mps + cfg.fuel_time_weight * plan.time_sec
        else:
            total += 1.0e6 + plan.fuel_mps
    return float(total), plans


def compare_cw_twobody_error(
    agent: AgentSpec,
    hvt: HVTSpec,
    *,
    cfg: Optional[TaskLayerConfig] = None,
) -> Dict[str, float]:
    """A1 experiment: CW vs two-body fuel/time discrepancy."""
    from dataclasses import replace

    cfg = cfg or TaskLayerConfig()
    cfg_cw = replace(cfg, dynamics_backend="cw")
    cfg_tb = replace(cfg, dynamics_backend="twobody")
    p_cw = evaluate_time_window(agent, hvt, cfg=cfg_cw, backend="cw")
    p_tb = evaluate_time_window(agent, hvt, cfg=cfg_tb, backend="twobody")
    return {
        "cw_fuel": p_cw.fuel_mps,
        "twobody_fuel": p_tb.fuel_mps,
        "fuel_abs_diff": abs(p_cw.fuel_mps - p_tb.fuel_mps),
        "cw_time": p_cw.time_sec,
        "twobody_time": p_tb.time_sec,
        "cw_feasible": float(p_cw.feasible),
        "twobody_feasible": float(p_tb.feasible),
        "cw_pos_err": p_cw.terminal_pos_error_m,
        "twobody_pos_err": p_tb.terminal_pos_error_m,
    }


def wrap_blue_coalition_fuel_time_cost(env, members: List[str], target_pos: np.ndarray):
    from orbital_game.blue_task_fuel_time import (
        coalition_fuel_time_cost as _blue_coalition_fuel_time_cost,
    )

    return _blue_coalition_fuel_time_cost(env, members, target_pos)
