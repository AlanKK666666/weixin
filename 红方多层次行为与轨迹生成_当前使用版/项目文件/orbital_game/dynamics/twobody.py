"""Nonlinear two-body *relative* propagator with discrete STM / Jacobian.

Used as a primary ``dynamics_backend="twobody"`` path for open-loop prediction,
closed-loop successive linearization, and execution rollouts.  ``cw`` remains
the regression / fast linear backend.  ``twobody_validate`` still means
optimisation on CW with a two-body residual check only.

Pulse controls are instantaneous Δv, then coast under two-body gravity with a
LVLH↔inertial embedding about a circular chief.  Optional LVLH perturbations
(J2 / drag) are applied as velocity increments each step.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    from .perturbations import PerturbationConfig

MU_EARTH = 3.986004418e14


def _chief_circular_at_angle(
    n: float, angle: float, mu: float = MU_EARTH
) -> tuple[np.ndarray, np.ndarray]:
    """Circular chief state in ECI at true anomaly ``angle`` (rad from epoch)."""

    a = (mu / (n * n)) ** (1.0 / 3.0)
    c, s = float(np.cos(angle)), float(np.sin(angle))
    r = np.array([a * c, a * s, 0.0], dtype=np.float64)
    v = np.array([-a * n * s, a * n * c, 0.0], dtype=np.float64)
    return r, v


def _chief_circular_state(n: float, mu: float = MU_EARTH) -> tuple[np.ndarray, np.ndarray]:
    """Circular chief at epoch (true anomaly 0)."""

    return _chief_circular_at_angle(n, 0.0, mu=mu)


def _lvlh_to_inertial(
    chief_r: np.ndarray,
    chief_v: np.ndarray,
    rel: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    r_hat = chief_r / max(float(np.linalg.norm(chief_r)), 1.0e-12)
    h = np.cross(chief_r, chief_v)
    h_hat = h / max(float(np.linalg.norm(h)), 1.0e-12)
    y_hat = np.cross(h_hat, r_hat)
    rot = np.column_stack((r_hat, y_hat, h_hat))
    pos = chief_r + rot @ rel[:3]
    omega = h / max(float(np.dot(chief_r, chief_r)), 1.0e-12)
    vel = chief_v + rot @ rel[3:] + np.cross(omega, rot @ rel[:3])
    return pos, vel


def _inertial_to_lvlh(
    chief_r: np.ndarray,
    chief_v: np.ndarray,
    pos: np.ndarray,
    vel: np.ndarray,
) -> np.ndarray:
    r_hat = chief_r / max(float(np.linalg.norm(chief_r)), 1.0e-12)
    h = np.cross(chief_r, chief_v)
    h_hat = h / max(float(np.linalg.norm(h)), 1.0e-12)
    y_hat = np.cross(h_hat, r_hat)
    rot = np.column_stack((r_hat, y_hat, h_hat))
    omega = h / max(float(np.dot(chief_r, chief_r)), 1.0e-12)
    rel_pos = rot.T @ (pos - chief_r)
    rel_vel = rot.T @ (vel - chief_v - np.cross(omega, pos - chief_r))
    return np.concatenate((rel_pos, rel_vel))


def _rk4_two_body(
    r: np.ndarray,
    v: np.ndarray,
    dt: float,
    mu: float,
    n_sub: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    h = float(dt) / max(int(n_sub), 1)

    def deriv(pos: np.ndarray, vel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        radius = max(float(np.linalg.norm(pos)), 1.0e-9)
        acc = -mu * pos / (radius**3)
        return vel, acc

    pos, vel = r.astype(np.float64).copy(), v.astype(np.float64).copy()
    for _ in range(max(int(n_sub), 1)):
        k1_r, k1_v = deriv(pos, vel)
        k2_r, k2_v = deriv(pos + 0.5 * h * k1_r, vel + 0.5 * h * k1_v)
        k3_r, k3_v = deriv(pos + 0.5 * h * k2_r, vel + 0.5 * h * k2_v)
        k4_r, k4_v = deriv(pos + h * k3_r, vel + h * k3_v)
        pos = pos + (h / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
        vel = vel + (h / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
    return pos, vel


def infer_mean_motion_from_A(A: np.ndarray, dt: float, default: float = 0.0011) -> float:
    """Extract chief mean motion from a discrete CW ``A`` when possible."""

    n_mean = float(default)
    try:
        a_cont = (np.asarray(A, dtype=np.float64) - np.eye(6)) / max(float(dt), 1.0e-9)
        n2 = max(float(a_cont[3, 0]) / 3.0, 0.0)
        if n2 > 0.0:
            n_mean = float(np.sqrt(n2))
    except Exception:
        pass
    return n_mean


def step_relative_twobody(
    state: np.ndarray,
    impulse_dv: np.ndarray,
    *,
    dt: float,
    n_mean: float,
    mu: float = MU_EARTH,
    step_index: int = 0,
    start_time_sec: Optional[float] = None,
    perturbation: Optional["PerturbationConfig"] = None,
) -> np.ndarray:
    """One impulsive Δv + two-body coast (+ optional LVLH perturbation).

    Epoch convention (must match multi-step chaining):
    - LVLH → ECI uses the chief at phase ``n·dt·step_index`` (start of the step);
    - ECI → LVLH uses the chief at phase ``n·dt·(step_index+1)`` (end of the step).

    Using a zero-phase chief for every start while returning into a cumulative
    end phase silently rotates the relative state and produces kilometre-scale
    free-drift errors. Instantaneous Δv is applied at the *start* of the coast;
    this is not equivalent to a ZOH acceleration held for the whole ``dt``.
    """

    duration = float(dt)
    if not np.isfinite(duration) or duration < 0:
        raise ValueError("Two-body duration must be finite and nonnegative")
    epoch = float(getattr(perturbation,"epoch_seconds",0.))+duration * int(step_index) if start_time_sec is None else float(start_time_sec)
    if not np.isfinite(epoch):
        raise ValueError("Two-body start epoch must be finite")
    # A long transfer uses the same <=10 s physical updates as execution.
    # Refresh perturbation at each coast boundary; applying a*800 once is not
    # equivalent to the actual J2/drag trajectory. The command is applied once.
    if duration > 10.0 + 1e-12:
        rel = np.asarray(state, dtype=np.float64).reshape(6).copy()
        elapsed = 0.0
        first = True
        while elapsed < duration - 1e-12:
            coast = min(10.0, duration - elapsed)
            rel = step_relative_twobody(rel, impulse_dv if first else np.zeros(3),
                dt=coast, n_mean=n_mean, mu=mu, start_time_sec=epoch + elapsed,
                perturbation=perturbation)
            first = False
            elapsed += coast
        return rel
    rel = np.asarray(state, dtype=np.float64).reshape(6).copy()
    rel[3:] = rel[3:] + np.asarray(impulse_dv, dtype=np.float64).reshape(3)
    multisource=perturbation is not None and str(perturbation.model)=="multisource"
    if perturbation is not None and str(getattr(perturbation, "model", "none")) != "none" and not multisource:
        from .perturbations import perturbation_delta_v

        rel[3:] = rel[3:] + perturbation_delta_v(
            rel, dt=float(dt), n_mean=float(n_mean), config=perturbation, mu=mu
        )
    angle0 = float(n_mean) * epoch
    angle1 = float(n_mean) * (epoch + duration)
    chief_r0, chief_v0 = _chief_circular_at_angle(float(n_mean), angle0, mu=mu)
    pos, vel = _lvlh_to_inertial(chief_r0, chief_v0, rel)
    if multisource:
        from .celestial import integrate_eci
        pos,vel=integrate_eci(pos,vel,start_time_s=epoch,dt=duration,mu=mu,config=perturbation)
    else:
        pos, vel = _rk4_two_body(pos, vel, float(dt), mu)
    chief_r1, chief_v1 = _chief_circular_at_angle(float(n_mean), angle1, mu=mu)
    return _inertial_to_lvlh(chief_r1, chief_v1, pos, vel)


def propagate_relative_twobody(
    state: np.ndarray,
    controls_dv: np.ndarray,
    *,
    dt: float,
    n_mean: float,
    mu: float = MU_EARTH,
    perturbation: Optional["PerturbationConfig"] = None,
) -> np.ndarray:
    """Coast under two-body gravity after each impulsive Δv (LVLH relative)."""

    controls = np.asarray(controls_dv, dtype=np.float64).reshape(-1, 3)
    horizon = len(controls)
    traj = np.zeros((horizon + 1, 6), dtype=np.float64)
    rel = np.asarray(state, dtype=np.float64).reshape(6).copy()
    traj[0] = rel
    for step, impulse in enumerate(controls):
        rel = step_relative_twobody(
            rel,
            impulse,
            dt=float(dt),
            n_mean=float(n_mean),
            mu=mu,
            step_index=step,
            perturbation=perturbation,
        )
        traj[step + 1] = rel
    return traj


def discrete_stm_jacobian(
    state: np.ndarray,
    impulse_dv: np.ndarray,
    *,
    dt: float,
    n_mean: float,
    mu: float = MU_EARTH,
    eps_state: float = 1.0e-2,
    eps_control: float = 1.0e-4,
    step_index: int = 0,
    perturbation: Optional["PerturbationConfig"] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Finite-difference discrete STM ``A`` (6×6) and input Jacobian ``B`` (6×3).

    Linearizes the one-step map
    ``x⁺ = f(x, u)`` about ``(state, impulse_dv)``.
    """

    x0 = np.asarray(state, dtype=np.float64).reshape(6)
    u0 = np.asarray(impulse_dv, dtype=np.float64).reshape(3)
    base = step_relative_twobody(
        x0,
        u0,
        dt=dt,
        n_mean=n_mean,
        mu=mu,
        step_index=step_index,
        perturbation=perturbation,
    )
    A = np.zeros((6, 6), dtype=np.float64)
    B = np.zeros((6, 3), dtype=np.float64)
    for i in range(6):
        dx = np.zeros(6, dtype=np.float64)
        dx[i] = eps_state
        A[:, i] = (
            step_relative_twobody(
                x0 + dx,
                u0,
                dt=dt,
                n_mean=n_mean,
                mu=mu,
                step_index=step_index,
                perturbation=perturbation,
            )
            - base
        ) / eps_state
    for j in range(3):
        du = np.zeros(3, dtype=np.float64)
        du[j] = eps_control
        B[:, j] = (
            step_relative_twobody(
                x0,
                u0 + du,
                dt=dt,
                n_mean=n_mean,
                mu=mu,
                step_index=step_index,
                perturbation=perturbation,
            )
            - base
        ) / eps_control
    return A, B


__all__ = [
    "MU_EARTH",
    "discrete_stm_jacobian",
    "infer_mean_motion_from_A",
    "propagate_relative_twobody",
    "step_relative_twobody",
]
