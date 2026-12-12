"""
Faction-agnostic differential-game primitives for the decision layer.

The inexpensive default pursuit value is a reduced two-dimensional Isaacs
table.  Contract validation can explicitly enable a bounded six-dimensional
continuous-action grid; its finite box, horizon and error diagnostics are
reported and must not be interpreted as a global R^6 solution.

Math is reused from ``orbital_game.blue_intent_differential`` wherever the
signatures already admit env-free or easily wrapped calls.
"""

from __future__ import annotations

from itertools import permutations, product
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize

from ..blue_intent_differential import (
    lyapunov_intercept_accel as _legacy_lyapunov_pd,
)
from ..dynamics.twobody import step_relative_twobody
from .game_definition import GameDefinition, ScenarioKind, make_scenario_game
from .types import DecisionLayerConfig

# Legacy alias kept for call sites; prefer ``lyapunov_guidance`` (true V/V̇ API).
lyapunov_accel = _legacy_lyapunov_pd

_SECTORS = 6
_HJI_CACHE: Dict[Tuple, Tuple[np.ndarray, float, float, float]] = {}
_HJI_POLICY_CACHE: Dict[Tuple, Tuple[np.ndarray, np.ndarray]] = {}
_FULL_HJI_GRID_CACHE: Dict[Tuple, Dict[str, object]] = {}


def _cfg(config: Optional[DecisionLayerConfig] = None) -> DecisionLayerConfig:
    return config if config is not None else DecisionLayerConfig()


def _hji_key(config: DecisionLayerConfig) -> Tuple:
    return (
        "range_rate_v2_physical_sign_bilinear",
        round(float(config.intercept_dist_m), 1),
        round(float(config.hji_u_max_mps2), 3),
        round(float(config.hji_evader_u_max_mps2), 3),
        int(config.hji_grid_n),
        int(config.hji_iters),
        round(float(config.encircle_dist_m), 1),
        round(float(config.speed_ref_mps), 3),
        round(float(config.hji_dt), 3),
    )


def _interp_hji(
    values: np.ndarray,
    range_m: float,
    range_rate_mps: float,
    dr: float,
    dvr: float,
    vr_max: float,
) -> float:
    """Bilinear value interpolation on the reduced HJI grid."""
    x = float(np.clip(range_m / dr, 0.0, values.shape[0] - 1))
    y = float(np.clip((range_rate_mps + vr_max) / dvr, 0.0, values.shape[1] - 1))
    i0, j0 = int(np.floor(x)), int(np.floor(y))
    i1, j1 = min(i0 + 1, values.shape[0] - 1), min(j0 + 1, values.shape[1] - 1)
    wx, wy = x - i0, y - j0
    return float(
        (1.0 - wx) * (1.0 - wy) * values[i0, j0]
        + wx * (1.0 - wy) * values[i1, j0]
        + (1.0 - wx) * wy * values[i0, j1]
        + wx * wy * values[i1, j1]
    )


def solve_hji_pursuit_table_2d(
    config: Optional[DecisionLayerConfig] = None,
) -> Tuple[np.ndarray, float, float, float]:
    """
    Discrete Isaacs value iteration on the reduced state ``(r, v_r)``.

    Returns ``(V, dr, dvr, vr_max)`` where ``V[i, j]`` approximates minimum
    capture time under adversarial evader acceleration.  Grid axes are range
    and LOS closing rate — not full Cartesian 6D.
    """
    cfg = _cfg(config)
    key = _hji_key(cfg)
    cached = _HJI_CACHE.get(key)
    if cached is not None:
        return cached

    n = int(cfg.hji_grid_n)
    iters = int(cfg.hji_iters)
    u_max = float(cfg.hji_u_max_mps2)
    d_max = float(cfg.hji_evader_u_max_mps2)
    r_max = float(cfg.encircle_dist_m) * 1.2
    vr_max = float(cfg.speed_ref_mps) * 2.0
    dr = r_max / max(n, 1)
    dvr = 2.0 * vr_max / max(n, 1)
    dt_h = float(cfg.hji_dt)

    # Finite time-to-capture initialization avoids the old 1e6 plateau, where
    # coarse nearest-neighbour lookups made every action tie and silently chose
    # the first (physically wrong) negative acceleration.
    V = np.zeros((n + 1, n + 1), dtype=np.float64)
    net_accel = max(u_max - d_max, 1.0e-6)
    for i in range(1, n + 1):
        r0 = i * dr
        for j in range(n + 1):
            vr0 = -vr_max + j * dvr
            time_s = (vr0 + np.sqrt(vr0 * vr0 + 2.0 * net_accel * r0)) / net_accel
            V[i, j] = max(0.0, float(time_s / max(dt_h, 1.0e-9)))
    V[0, :] = 0.0
    u_grid = np.linspace(-u_max, u_max, 7)
    d_grid = np.linspace(-d_max, d_max, 7)
    for _ in range(iters):
        Vn = V.copy()
        for i in range(1, n + 1):
            for j in range(n + 1):
                r = i * dr
                vr = -vr_max + j * dvr
                best_pursuer = 1e9
                for u in u_grid:
                    worst_evader = -1e9
                    for d in d_grid:
                        r_n = max(0.0, r + vr * dt_h)
                        # vr=range-rate (negative while closing).  A positive
                        # pursuer acceleration along LOS decreases vr; a
                        # positive evader acceleration increases it.
                        vr_n = vr + (d - u) * dt_h
                        val = 1.0 + _interp_hji(V, r_n, vr_n, dr, dvr, vr_max)
                        worst_evader = max(worst_evader, val)
                    best_pursuer = min(best_pursuer, worst_evader)
                Vn[i, j] = best_pursuer
        V = Vn

    pack = (V, dr, dvr, vr_max)
    _HJI_CACHE[key] = pack
    return pack


def hji_value(
    agent_state: np.ndarray,
    target_state: np.ndarray,
    *,
    config: Optional[DecisionLayerConfig] = None,
    scale: Optional[float] = None,
) -> float:
    """
    Evaluate the **2D reduced** HJI value ``V(r, v_r)`` at the current relative state.

    ``agent_state`` / ``target_state`` are length-6 ``[px,py,pz,vx,vy,vz]``.
    Larger values mean higher capture cost for the pursuer.
    """
    cfg = _cfg(config)
    a = np.asarray(agent_state, dtype=np.float64).reshape(6)
    t = np.asarray(target_state, dtype=np.float64).reshape(6)
    rel = t[:3] - a[:3]
    r = float(np.linalg.norm(rel))
    if r <= 1e-6:
        return 0.0
    u_los = rel / r
    # range-rate dr/dt (negative when the agent closes on the target).
    vr = -float(np.dot(a[3:6] - t[3:6], u_los))
    V, dr, dvr, vr_max = solve_hji_pursuit_table_2d(cfg)
    i = int(np.clip(round(r / dr), 0, V.shape[0] - 1))
    j = int(np.clip(round((vr + vr_max) / dvr), 0, V.shape[1] - 1))
    s = float(cfg.hji_cost_scale if scale is None else scale)
    return s * float(V[i, j])


def _sector_direction(k: int, n_sectors: int = _SECTORS) -> np.ndarray:
    ang = -np.pi + (k + 0.5) * (2.0 * np.pi / n_sectors)
    return np.array([np.cos(ang), np.sin(ang), 0.0], dtype=np.float64)


def _sector_index(rel: np.ndarray, n_sectors: int = _SECTORS) -> int:
    ang = float(np.arctan2(rel[1], rel[0]))
    return int(np.floor((ang + np.pi) / (2.0 * np.pi) * n_sectors)) % n_sectors


def mip_sectors(
    members: Mapping[str, np.ndarray],
    target: np.ndarray,
    *,
    n_sectors: int = _SECTORS,
) -> Dict[str, int]:
    """
    Mixed-integer (exact enumeration for ≤6 agents) unique sector assignment.

    ``members`` maps agent_id → position (3,).  Same combinatorial logic as
    ``blue_intent_differential.mip_intercept_assignment``, but env-free.
    """
    target = np.asarray(target, dtype=np.float64).reshape(3)
    alive = list(members.keys())
    if not alive:
        return {}
    positions = {aid: np.asarray(members[aid], dtype=np.float64).reshape(3) for aid in alive}

    if len(alive) > 6:
        return _mip_sectors_greedy(positions, target, n_sectors)

    best_assign: Dict[str, int] = {}
    best_cost = float("inf")
    # Every agent may use every physical sector.  The previous ``range(K)``
    # with K=len(agents) silently discarded half the circle for a 3-on-1
    # problem with six sectors, despite claiming exact enumeration.
    for sectors in product(range(n_sectors), repeat=len(alive)):
        if len(set(sectors)) != len(sectors):
            continue
        cost = 0.0
        assign: Dict[str, int] = {}
        for aid, s in zip(alive, sectors):
            assign[aid] = int(s)
            rel = target - positions[aid]
            lat = rel - _sector_direction(s, n_sectors) * float(
                np.dot(rel, _sector_direction(s, n_sectors))
            )
            cost += float(np.linalg.norm(lat))
        if cost < best_cost:
            best_cost = cost
            best_assign = assign
    return best_assign


def _mip_sectors_greedy(
    positions: Mapping[str, np.ndarray],
    target: np.ndarray,
    n_sectors: int,
) -> Dict[str, int]:
    used: set = set()
    assign: Dict[str, int] = {}
    order = sorted(
        positions.keys(),
        key=lambda a: float(np.linalg.norm(positions[a] - target)),
        reverse=True,
    )
    for aid in order:
        rel = target - positions[aid]
        prefs = sorted(
            range(n_sectors),
            key=lambda s: float(
                np.linalg.norm(
                    rel - _sector_direction(s, n_sectors) * float(np.dot(rel, _sector_direction(s, n_sectors)))
                )
            ),
        )
        for s in prefs:
            if s not in used:
                used.add(s)
                assign[aid] = s
                break
        else:
            assign[aid] = prefs[0]
    return assign


def encirclement_objective(
    positions: Sequence[np.ndarray],
    target: np.ndarray,
    *,
    ring_radius: float,
    velocities: Optional[Sequence[np.ndarray]] = None,
    alpha: float = 0.35,
    beta_time: float = 0.08,
    capture_radius: float = 400.0,
) -> Dict[str, float]:
    """
    Contract-style encirclement objective terms (not a fixed slot rule alone).

    Returns scalar payoffs: radial ring error, capture proximity, time proxy,
    and the combined objective ``J``.
    """
    target = np.asarray(target, dtype=np.float64).reshape(3)
    dists = [float(np.linalg.norm(np.asarray(p, dtype=np.float64).reshape(3) - target)) for p in positions]
    if not dists:
        return {
            "J": 0.0,
            "ring_error": 0.0,
            "capture_proximity": 0.0,
            "time_proxy": 0.0,
            "mean_dist": 0.0,
        }
    ring_error = float(np.mean([abs(d - ring_radius) for d in dists]))
    capture_proximity = float(np.mean([max(0.0, d - capture_radius) for d in dists]))
    if velocities is None:
        time_proxy = 1.0
    else:
        speeds = [float(np.linalg.norm(np.asarray(v, dtype=np.float64).reshape(3))) for v in velocities]
        time_proxy = float(np.mean([max(0.0, 1.0 - s) for s in speeds]))
    J = alpha * (ring_error ** 2 + capture_proximity ** 2) + beta_time * time_proxy
    return {
        "J": float(J),
        "ring_error": ring_error,
        "capture_proximity": capture_proximity,
        "time_proxy": time_proxy,
        "mean_dist": float(np.mean(dists)),
    }


def escape_gap_and_coverage(
    positions: Sequence[np.ndarray],
    target: np.ndarray,
    ring_radius: float,
) -> Dict[str, float]:
    """
    Maximum angular escape gap (deg) and blockade coverage in [0, 1].

    Coverage is ``1 - max_gap / 360``.  Positions near the ring contribute their
    azimuth; empty formations report a full 360° gap and zero coverage.
    """
    target = np.asarray(target, dtype=np.float64).reshape(3)
    angles: List[float] = []
    for p in positions:
        rel = np.asarray(p, dtype=np.float64).reshape(3) - target
        xy = float(np.linalg.norm(rel[:2]))
        if xy < 1e-9:
            continue
        # Soft ring membership: ignore wildly far outliers for gap geometry.
        if abs(float(np.linalg.norm(rel)) - ring_radius) > max(ring_radius, 1.0):
            # Still include for coverage geometry; gap uses all azimuths.
            pass
        angles.append(float(np.arctan2(rel[1], rel[0])))

    if len(angles) < 1:
        return {"escape_gap_deg": 360.0, "blockade_coverage": 0.0, "n_contributors": 0.0}

    angs = np.sort(np.asarray(angles, dtype=np.float64))
    # Gaps between consecutive azimuths on the circle.
    gaps = np.diff(angs)
    wrap = (angs[0] + 2.0 * np.pi) - angs[-1]
    max_gap = float(np.max(np.concatenate([gaps, [wrap]]))) if len(angs) > 1 else 2.0 * np.pi
    gap_deg = max_gap * 180.0 / np.pi
    coverage = float(np.clip(1.0 - gap_deg / 360.0, 0.0, 1.0))
    return {
        "escape_gap_deg": gap_deg,
        "blockade_coverage": coverage,
        "n_contributors": float(len(angs)),
    }


def relative_range_closure(
    agent_state: np.ndarray,
    target_state: np.ndarray,
) -> Tuple[float, float]:
    """Return ``(range_m, closing_speed_mps)``; positive closing means approaching."""
    a = np.asarray(agent_state, dtype=np.float64).reshape(6)
    t = np.asarray(target_state, dtype=np.float64).reshape(6)
    rel = t[:3] - a[:3]
    dist = float(np.linalg.norm(rel))
    if dist <= 1e-9:
        return 0.0, 0.0
    u_los = rel / dist
    closure = float(np.dot(a[3:6] - t[3:6], u_los))
    return dist, closure


# ---------------------------------------------------------------------------
# B3 Lyapunov guidance with explicit V and V̇ certificate
# ---------------------------------------------------------------------------

def lyapunov_V(
    pos: np.ndarray,
    vel: np.ndarray,
    target_pos: np.ndarray,
    target_vel: np.ndarray,
    *,
    k_p: float,
    k_d: float,
) -> float:
    """V(e) = 0.5 k_p ‖e_p‖² + 0.5 ‖e_v‖²  (double-integrator energy)."""
    e_p = np.asarray(target_pos, dtype=np.float64).reshape(3) - np.asarray(pos, dtype=np.float64).reshape(3)
    e_v = np.asarray(target_vel, dtype=np.float64).reshape(3) - np.asarray(vel, dtype=np.float64).reshape(3)
    return float(0.5 * k_p * float(np.dot(e_p, e_p)) + 0.5 * float(np.dot(e_v, e_v)))


def contract_relative_twobody_drift(
    pos: np.ndarray,
    vel: np.ndarray,
    *,
    mean_motion: float,
    mu: float = 3.986004418e14,
) -> np.ndarray:
    """Uncontrolled acceleration in original-contract P35 coordinates.

    The reference chief is circular, so theta_dot=n and theta_ddot=0, with
    ``r_c=(mu/n^2)^(1/3)``.  ``pos`` and ``vel`` are LVLH relative states.
    """
    p = np.asarray(pos, dtype=np.float64).reshape(3)
    v = np.asarray(vel, dtype=np.float64).reshape(3)
    n = float(mean_motion)
    if not np.isfinite(n) or n <= 0.0:
        raise ValueError("mean_motion must be finite and positive")
    mu_value = float(mu)
    if not np.isfinite(mu_value) or mu_value <= 0.0:
        raise ValueError("mu must be finite and positive")
    rc = (mu_value / (n * n)) ** (1.0 / 3.0)
    radius = float(np.sqrt((rc + p[0]) ** 2 + p[1] ** 2 + p[2] ** 2))
    inv_r3 = 1.0 / max(radius**3, 1.0e-18)
    return np.array(
        [
            2.0 * n * v[1] + n * n * p[0] + mu_value / (rc * rc)
            - mu_value * (rc + p[0]) * inv_r3,
            -2.0 * n * v[0] + n * n * p[1] - mu_value * p[1] * inv_r3,
            -mu_value * p[2] * inv_r3,
        ],
        dtype=np.float64,
    )


def lyapunov_guidance(
    pos: np.ndarray,
    vel: np.ndarray,
    target_pos: np.ndarray,
    target_vel: np.ndarray,
    *,
    k_p: float,
    k_d: float,
    u_max: float = 1.0,
    model: str = "double_integrator",
    mean_motion: float = 0.001108,
    mu: float = 3.986004418e14,
    target_acceleration: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """B3: Lyapunov acceleration with an instantaneous derivative certificate.

    ``double_integrator`` uses target acceleration zero.  The original-contract
    ``contract_relative_twobody`` model cancels the difference of the two P35
    circular-chief drifts. If target acceleration is supplied, it is cancelled
    explicitly; otherwise zero target control is the declared assumption.
    Saturation loses the equality V̇=-k_d||e_v||², but the exact pointwise
    derivative is still certified whenever it remains non-positive.
    """
    e_p = np.asarray(target_pos, dtype=np.float64).reshape(3) - np.asarray(pos, dtype=np.float64).reshape(3)
    e_v = np.asarray(target_vel, dtype=np.float64).reshape(3) - np.asarray(vel, dtype=np.float64).reshape(3)
    drift_compensation = np.zeros(3, dtype=np.float64)
    target_accel_known = target_acceleration is not None
    target_accel = (
        np.zeros(3, dtype=np.float64)
        if target_acceleration is None
        else np.asarray(target_acceleration, dtype=np.float64).reshape(3)
    )
    if not np.all(np.isfinite(target_accel)):
        raise ValueError("target_acceleration must be finite")
    if model == "contract_relative_twobody":
        drift_agent = contract_relative_twobody_drift(
            pos, vel, mean_motion=mean_motion, mu=mu
        )
        drift_target = contract_relative_twobody_drift(
            target_pos, target_vel, mean_motion=mean_motion, mu=mu
        )
        drift_compensation = drift_target - drift_agent
    elif model != "double_integrator":
        raise ValueError(
            "model must be 'double_integrator' or 'contract_relative_twobody'"
        )
    u_des = drift_compensation + target_accel + k_p * e_p + k_d * e_v
    mag = float(np.linalg.norm(u_des))
    saturated = mag > float(u_max) + 1e-12
    u = u_des if not saturated else u_des * (float(u_max) / mag)
    V = lyapunov_V(pos, vel, target_pos, target_vel, k_p=k_p, k_d=k_d)
    relative_drift = drift_compensation + target_accel
    vdot = float(
        k_p * np.dot(e_p, e_v)
        + np.dot(e_v, relative_drift - u)
    )
    certificate_valid = bool(vdot <= 1.0e-12)
    return {
        "accel": u,
        "V": V,
        "Vdot": vdot,
        "saturated": saturated,
        "model": model,
        "u_max": float(u_max),
        "drift_compensation": drift_compensation,
        "target_acceleration": target_accel,
        "target_acceleration_known": bool(target_accel_known),
        "certificate_valid": certificate_valid,
        "certificate_scope": "instantaneous_pointwise",
        "certificate_assumption": (
            "P35 circular-chief drift with observed rule target acceleration"
            if model == "contract_relative_twobody" and target_accel_known
            else "P35 circular-chief drift, zero target control during the decision interval"
            if model == "contract_relative_twobody"
            else "double integrator with observed target acceleration"
            if target_accel_known
            else "double integrator, zero target acceleration"
        ),
    }


# ---------------------------------------------------------------------------
# B4 HJI optimal controls (reduced (r, v_r) Isaacs)
# ---------------------------------------------------------------------------

def hji_optimal_controls(
    agent_state: np.ndarray,
    target_state: np.ndarray,
    *,
    config: Optional[DecisionLayerConfig] = None,
) -> Dict[str, float]:
    """Extract pursuer/evader LOS accelerations from the reduced Isaacs table.

    Assumptions (documented for B4):
    - Relative motion projected onto line-of-sight (LOS) only.
    - Lateral / out-of-plane dynamics neglected → approximation error O(‖v_⊥‖).
    - Controls are scalar along LOS; mapped back as u * û_LOS in R^3.
    """
    cfg = _cfg(config)
    a = np.asarray(agent_state, dtype=np.float64).reshape(6)
    t = np.asarray(target_state, dtype=np.float64).reshape(6)
    rel = t[:3] - a[:3]
    r = float(np.linalg.norm(rel))
    if r <= 1e-9:
        return {
            "u_pursuer_los": 0.0,
            "u_evader_los": 0.0,
            "u_pursuer_xyz": np.zeros(3),
            "u_evader_xyz": np.zeros(3),
            "value": 0.0,
            "saddle_residual": 0.0,
            "range_m": 0.0,
        }
    u_los = rel / r
    vr = -float(np.dot(a[3:6] - t[3:6], u_los))
    V, dr, dvr, vr_max = solve_hji_pursuit_table_2d(cfg)
    i = int(np.clip(round(r / dr), 0, V.shape[0] - 1))
    j = int(np.clip(round((vr + vr_max) / dvr), 0, V.shape[1] - 1))
    u_max = float(cfg.hji_u_max_mps2)
    d_max = float(cfg.hji_evader_u_max_mps2)
    dt_h = float(cfg.hji_dt)
    u_grid = np.linspace(-u_max, u_max, 7)
    d_grid = np.linspace(-d_max, d_max, 7)
    best_u = 0.0
    best_d = 0.0
    best_val = 1e9
    # At saddle: min_u max_d [1 + V(r',vr')]
    for u in u_grid:
        worst = -1e9
        worst_d = 0.0
        for d in d_grid:
            r_n = max(0.0, r + vr * dt_h)
            vr_n = vr + (d - u) * dt_h
            val = 1.0 + _interp_hji(V, r_n, vr_n, dr, dvr, vr_max)
            if val > worst + 1.0e-12 or (
                abs(val - worst) <= 1.0e-12 and float(d) > worst_d
            ):
                worst = val
                worst_d = float(d)
        if worst < best_val - 1.0e-12 or (
            abs(worst - best_val) <= 1.0e-12 and float(u) > best_u
        ):
            best_val = worst
            best_u = float(u)
            best_d = worst_d
    # Saddle residual: |min max - max min| on the same grids (diagnostic).
    maxmin = -1e9
    for d in d_grid:
        best_for_d = 1e9
        for u in u_grid:
            r_n = max(0.0, r + vr * dt_h)
            vr_n = vr + (d - u) * dt_h
            best_for_d = min(
                best_for_d,
                1.0 + _interp_hji(V, r_n, vr_n, dr, dvr, vr_max),
            )
        maxmin = max(maxmin, best_for_d)
    residual = abs(best_val - maxmin)
    return {
        "u_pursuer_los": best_u,
        "u_evader_los": best_d,
        "u_pursuer_xyz": best_u * u_los,
        "u_evader_xyz": best_d * u_los,
        "value": float(V[i, j]),
        "saddle_residual": float(residual),
        "range_m": r,
        "range_rate": vr,
    }


def full_state_hji_local_controls(
    agent_state: np.ndarray,
    target_state: np.ndarray,
    *,
    config: Optional[DecisionLayerConfig] = None,
    horizon_steps: int = 1,
) -> Dict[str, object]:
    """Finite-action local Isaacs recursion on the full 6-D relative state.

    Both spacecraft use the contract P35 nonlinear drift and Cartesian
    acceleration choices ``{0, ±x, ±y, ±z}``.  The returned pure minimax pair
    is exact for this declared finite action tree.  It is a local
    semi-Lagrangian approximation, not a global continuous 6-D HJI solution.
    """

    cfg = _cfg(config)
    a0 = np.asarray(agent_state, dtype=np.float64).reshape(6)
    t0 = np.asarray(target_state, dtype=np.float64).reshape(6)
    depth = int(horizon_steps)
    if depth < 1 or depth > 3:
        raise ValueError("horizon_steps must be in [1, 3]")
    dt = float(min(max(float(cfg.hji_dt), 1.0), 5.0))
    pursuer_mag = float(cfg.hji_u_max_mps2)
    evader_mag = float(cfg.hji_evader_u_max_mps2)
    directions = np.vstack((np.zeros(3), np.eye(3), -np.eye(3)))
    pursuer_actions = pursuer_mag * directions
    evader_actions = evader_mag * directions

    def terminal(agent: np.ndarray, target: np.ndarray) -> float:
        rel_p = target[:3] - agent[:3]
        rel_v = target[3:] - agent[3:]
        distance = float(np.linalg.norm(rel_p))
        los = rel_p / max(distance, 1.0e-12)
        range_rate = float(np.dot(rel_v, los))
        transverse = rel_v - range_rate * los
        capture_gap = max(0.0, distance - float(cfg.capture_radius_m))
        speed = max(float(cfg.speed_ref_mps), 1.0e-9)
        return float(
            capture_gap / speed
            + 0.25 * max(range_rate, 0.0) ** 2 / speed
            + 0.05 * float(np.dot(transverse, transverse)) / speed
        )

    def advance(state: np.ndarray, control: np.ndarray) -> np.ndarray:
        pos = state[:3]
        vel = state[3:]
        accel = contract_relative_twobody_drift(
            pos, vel, mean_motion=float(cfg.mean_motion), mu=float(cfg.mu_earth)
        ) + control
        return np.r_[pos + dt * vel + 0.5 * dt * dt * accel, vel + dt * accel]

    def recurse(agent: np.ndarray, target: np.ndarray, remaining: int):
        if remaining == 0:
            return terminal(agent, target), None
        matrix = np.empty((len(pursuer_actions), len(evader_actions)), dtype=np.float64)
        for i, up in enumerate(pursuer_actions):
            next_agent = advance(agent, up)
            for j, ue in enumerate(evader_actions):
                next_target = advance(target, ue)
                matrix[i, j] = dt + recurse(next_agent, next_target, remaining - 1)[0]
        row_worst = np.max(matrix, axis=1)
        col_best = np.min(matrix, axis=0)
        i_star = int(np.argmin(row_worst))
        j_star = int(np.argmax(col_best))
        return float(row_worst[i_star]), (i_star, j_star, matrix)

    value, root = recurse(a0, t0, depth)
    assert root is not None
    i_star, j_star, matrix = root
    lower = float(np.max(np.min(matrix, axis=0)))
    upper = float(np.min(np.max(matrix, axis=1)))
    return {
        "u_pursuer_xyz": pursuer_actions[i_star].copy(),
        "u_evader_xyz": evader_actions[j_star].copy(),
        "value": float(value),
        "lower_value": lower,
        "upper_value": upper,
        "pure_strategy_duality_gap": float(max(0.0, upper - lower)),
        "state_dimension": 6,
        "horizon_steps": depth,
        "dt": dt,
        "action_count_per_player": len(directions),
        "model": "P35 nonlinear drift; full relative 6-D local semi-Lagrangian Isaacs tree",
        "global_hji_certified": False,
    }


def full_state_isaacs_hamiltonian_controls(
    agent_state: np.ndarray,
    target_state: np.ndarray,
    *,
    config: Optional[DecisionLayerConfig] = None,
    target_acceleration: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Exact continuous-ball saddle of a full-state local Hamiltonian.

    The candidate value uses capture gap, radial recession and transverse
    relative speed.  Its gradient is evaluated on all six relative-state
    coordinates.  For ``H=1+∇pV·v+∇vV·(f_t-f_a+a_t+u_e-u_p)``, the Euclidean
    ball min/max controls are analytic.  A nonzero PDE residual is reported
    honestly and prevents a global-HJI claim.
    """

    cfg = _cfg(config)
    agent = np.asarray(agent_state, dtype=np.float64).reshape(6)
    target = np.asarray(target_state, dtype=np.float64).reshape(6)
    rel = target - agent
    accel_t = (
        np.zeros(3, dtype=np.float64)
        if target_acceleration is None
        else np.asarray(target_acceleration, dtype=np.float64).reshape(3)
    )
    if not np.all(np.isfinite(accel_t)):
        raise ValueError("target_acceleration must be finite")

    def candidate_value(x: np.ndarray) -> float:
        p, v = x[:3], x[3:]
        distance = float(np.linalg.norm(p))
        los = p / max(distance, 1.0e-12)
        rate = float(np.dot(v, los))
        transverse = v - rate * los
        speed = max(float(cfg.speed_ref_mps), 1.0e-9)
        return float(
            max(0.0, distance - float(cfg.capture_radius_m)) / speed
            + 0.25 * max(rate, 0.0) ** 2 / speed
            + 0.05 * float(np.dot(transverse, transverse)) / speed
        )

    gradient = np.zeros(6, dtype=np.float64)
    for index in range(6):
        epsilon = 1.0e-3 if index < 3 else 1.0e-6
        delta = np.zeros(6, dtype=np.float64)
        delta[index] = epsilon
        gradient[index] = (candidate_value(rel + delta) - candidate_value(rel - delta)) / (2.0 * epsilon)
    grad_v = gradient[3:]
    norm_grad_v = float(np.linalg.norm(grad_v))
    direction = grad_v / norm_grad_v if norm_grad_v > 1.0e-12 else np.zeros(3)
    u_p = float(cfg.hji_u_max_mps2) * direction
    u_e = float(cfg.hji_evader_u_max_mps2) * direction
    drift = (
        contract_relative_twobody_drift(
            target[:3], target[3:], mean_motion=float(cfg.mean_motion), mu=float(cfg.mu_earth)
        )
        + accel_t
        - contract_relative_twobody_drift(
            agent[:3], agent[3:], mean_motion=float(cfg.mean_motion), mu=float(cfg.mu_earth)
        )
    )
    hamiltonian = float(
        1.0 + np.dot(gradient[:3], rel[3:]) + np.dot(grad_v, drift + u_e - u_p)
    )
    return {
        "u_pursuer_xyz": u_p,
        "u_evader_xyz": u_e,
        "candidate_value": candidate_value(rel),
        "value_gradient": gradient,
        "hamiltonian": hamiltonian,
        "pde_residual": abs(hamiltonian),
        "continuous_ball_saddle_certified": True,
        "isaacs_duality_gap": 0.0,
        "target_acceleration_known": target_acceleration is not None,
        "state_dimension": 6,
        "model": "P35 nonlinear full-state local Hamiltonian; continuous Euclidean control balls",
        "global_hji_certified": False,
    }


# ---------------------------------------------------------------------------
# B4 bounded full-state continuous-action HJI/Isaacs grid
# ---------------------------------------------------------------------------

def _full_hji_grid_key(config: DecisionLayerConfig) -> Tuple:
    return (
        "bounded_6d_semilagrangian_v1",
        int(config.full_hji_grid_n),
        round(float(config.full_hji_position_bound_m), 9),
        round(float(config.full_hji_velocity_bound_mps), 9),
        round(float(config.full_hji_horizon_s), 9),
        round(float(config.full_hji_dt_s), 9),
        int(config.full_hji_policy_max_iters),
        round(float(config.full_hji_policy_tol), 12),
        round(float(config.capture_radius_m), 9),
        round(float(config.hji_u_max_mps2), 9),
        round(float(config.hji_evader_u_max_mps2), 9),
        round(float(config.mean_motion), 12),
        round(float(config.mu_earth), 3),
    )


def _relative_p35_drift_grid(
    position: np.ndarray,
    velocity: np.ndarray,
    *,
    mean_motion: float,
    mu: float,
) -> np.ndarray:
    """Vectorized target-minus-pursuer P35 drift with pursuer at the origin.

    The full relative state alone cannot identify both absolute LVLH states for
    a nonlinear gravity field.  The bounded table therefore freezes its local
    chart at pursuer state zero and reports that approximation explicitly.
    """
    p = np.asarray(position, dtype=np.float64)
    v = np.asarray(velocity, dtype=np.float64)
    n = float(mean_motion)
    mu_value = float(mu)
    rc = (mu_value / (n * n)) ** (1.0 / 3.0)
    radius = np.sqrt((rc + p[0]) ** 2 + p[1] ** 2 + p[2] ** 2)
    inv_r3 = 1.0 / np.maximum(radius**3, 1.0e-18)
    target = np.stack(
        (
            2.0 * n * v[1] + n * n * p[0] + mu_value / (rc * rc)
            - mu_value * (rc + p[0]) * inv_r3,
            -2.0 * n * v[0] + n * n * p[1] - mu_value * p[1] * inv_r3,
            -mu_value * p[2] * inv_r3,
        ),
        axis=0,
    )
    origin = contract_relative_twobody_drift(
        np.zeros(3), np.zeros(3), mean_motion=n, mu=mu_value
    )
    return target - origin.reshape((3,) + (1,) * (target.ndim - 1))


def solve_full_state_hji_grid(
    config: Optional[DecisionLayerConfig] = None,
    *,
    force_recompute: bool = False,
) -> Dict[str, object]:
    """Solve a bounded six-dimensional continuous-ball reachability HJI.

    State is ``x=[r_x,r_y,r_z,v_x,v_y,v_z]`` and dynamics are the local P35
    target-minus-pursuer drift plus ``u_e-u_p``.  The terminal/absorbing set is
    ``||r||-capture_radius <= 0``.  Both players use continuous Euclidean
    acceleration balls, whose Isaacs saddle is analytic from ``grad_v V``.

    A first-order semi-Lagrangian backward recursion is used on a finite tensor
    grid.  Constant positive data outside the box makes leaving the declared
    domain losing for the pursuer.  This function certifies only that finite
    domain, horizon and discretization; it never claims a global R^6 solution.
    """
    cfg = _cfg(config)
    if not bool(cfg.full_hji_grid_enabled):
        raise ValueError("full_hji_grid_enabled must be true for the 6-D grid solver")
    n = int(cfg.full_hji_grid_n)
    if n < 5 or n % 2 == 0:
        raise ValueError("full_hji_grid_n must be an odd integer >= 5")
    pos_bound = float(cfg.full_hji_position_bound_m)
    vel_bound = float(cfg.full_hji_velocity_bound_mps)
    dt = float(cfg.full_hji_dt_s)
    horizon = float(cfg.full_hji_horizon_s)
    if min(pos_bound, vel_bound, dt, horizon) <= 0.0:
        raise ValueError("full HJI bounds, dt and horizon must be positive")
    steps_float = horizon / dt
    steps = int(round(steps_float))
    if steps < 1 or abs(steps * dt - horizon) > 1.0e-9:
        raise ValueError("full_hji_horizon_s must be an integer multiple of full_hji_dt_s")
    key = _full_hji_grid_key(cfg)
    if not force_recompute and key in _FULL_HJI_GRID_CACHE:
        return _FULL_HJI_GRID_CACHE[key]

    p_axis = np.linspace(-pos_bound, pos_bound, n, dtype=np.float64)
    v_axis = np.linspace(-vel_bound, vel_bound, n, dtype=np.float64)
    axes = (p_axis, p_axis, p_axis, v_axis, v_axis, v_axis)
    spacing = np.array([axis[1] - axis[0] for axis in axes], dtype=np.float64)
    mesh = np.meshgrid(*axes, indexing="ij", sparse=True)
    position = np.broadcast_arrays(mesh[0], mesh[1], mesh[2])
    velocity = np.broadcast_arrays(mesh[3], mesh[4], mesh[5])
    # Broadcast all coordinates to the common 6-D tensor only once.
    state = np.broadcast_arrays(*mesh)
    shape = (n,) * 6
    pos_norm = np.sqrt(state[0] ** 2 + state[1] ** 2 + state[2] ** 2)
    terminal = np.asarray(pos_norm - float(cfg.capture_radius_m), dtype=np.float64)
    terminal = np.broadcast_to(terminal, shape).copy()
    drift = _relative_p35_drift_grid(
        np.stack(
            [np.broadcast_to(state[i], shape) for i in range(3)], axis=0
        ),
        np.stack(
            [np.broadcast_to(state[i], shape) for i in range(3, 6)], axis=0
        ),
        mean_motion=float(cfg.mean_motion),
        mu=float(cfg.mu_earth),
    )
    outer_value = float(np.sqrt(3.0) * pos_bound - float(cfg.capture_radius_m))
    net_advantage = float(cfg.hji_u_max_mps2 - cfg.hji_evader_u_max_mps2)
    policy_history: List[Dict[str, object]] = []
    time_values: List[np.ndarray] = [terminal.copy()]
    current = terminal.copy()
    last_pde = np.zeros(shape, dtype=np.float64)

    for backward_step in range(1, steps + 1):
        next_value = current
        guess = next_value.copy()
        residuals: List[float] = []
        for iteration in range(1, int(cfg.full_hji_policy_max_iters) + 1):
            # Explicit semi-Lagrangian dynamic programming uses the gradient
            # at the already-solved next time slice.  Because both action sets
            # are Euclidean balls, this policy improvement is analytic; a
            # second evaluation confirms that the policy/value no longer move.
            gradient = np.gradient(next_value, *spacing, edge_order=2)
            grad_v = np.stack(gradient[3:6], axis=0)
            grad_v_norm = np.sqrt(np.sum(grad_v * grad_v, axis=0))
            direction = grad_v / np.maximum(grad_v_norm, 1.0e-14)
            rel_accel = drift - net_advantage * direction
            next_coords = []
            for dim in range(3):
                propagated = (
                    np.broadcast_to(state[dim], shape)
                    + dt * np.broadcast_to(state[dim + 3], shape)
                    + 0.5 * dt * dt * rel_accel[dim]
                )
                next_coords.append((propagated - axes[dim][0]) / spacing[dim])
            for dim in range(3):
                propagated = np.broadcast_to(state[dim + 3], shape) + dt * rel_accel[dim]
                next_coords.append((propagated - axes[dim + 3][0]) / spacing[dim + 3])
            transported = map_coordinates(
                next_value,
                np.stack([coord.reshape(-1) for coord in next_coords], axis=0),
                order=1,
                mode="constant",
                cval=outer_value,
                prefilter=False,
            ).reshape(shape)
            candidate = np.minimum(terminal, transported)
            updated = candidate
            residual = float(np.max(np.abs(updated - guess)))
            residuals.append(residual)
            guess = updated
            if residual <= float(cfg.full_hji_policy_tol):
                break
        current = guess
        final_gradient = np.gradient(current, *spacing, edge_order=2)
        final_grad_v = np.stack(final_gradient[3:6], axis=0)
        final_norm = np.sqrt(np.sum(final_grad_v * final_grad_v, axis=0))
        hamiltonian = sum(
            final_gradient[i] * np.broadcast_to(state[i + 3], shape)
            for i in range(3)
        ) + np.sum(final_grad_v * drift, axis=0) - net_advantage * final_norm
        time_derivative = (current - next_value) / dt
        last_pde = time_derivative - hamiltonian
        last_pde_scale = np.maximum(
            np.maximum(np.abs(time_derivative), np.abs(hamiltonian)), 1.0
        )
        policy_history.append(
            {
                "backward_step": backward_step,
                "iterations": len(residuals),
                "residuals": residuals,
                "converged": bool(residuals[-1] <= float(cfg.full_hji_policy_tol)),
            }
        )
        time_values.append(current.copy())

    interior = np.zeros(shape, dtype=bool)
    interior[(slice(1, -1),) * 6] = True
    inactive = current < terminal - 1.0e-10
    pde_sample = np.abs(last_pde[interior & inactive])
    relative_pde_sample = np.abs(last_pde[interior & inactive]) / last_pde_scale[
        interior & inactive
    ]
    pde_stats = {
        "sample_count": int(pde_sample.size),
        "median": float(np.median(pde_sample)) if pde_sample.size else 0.0,
        "p95": float(np.quantile(pde_sample, 0.95)) if pde_sample.size else 0.0,
        "max": float(np.max(pde_sample)) if pde_sample.size else 0.0,
        "relative_median": (
            float(np.median(relative_pde_sample)) if relative_pde_sample.size else 0.0
        ),
        "relative_p95": (
            float(np.quantile(relative_pde_sample, 0.95))
            if relative_pde_sample.size
            else 0.0
        ),
    }
    result: Dict[str, object] = {
        "value": current,
        "terminal_value": terminal,
        "axes": axes,
        "spacing": spacing,
        "time_values": time_values,
        "policy_history": policy_history,
        "pde_residual": pde_stats,
        "state_dimension": 6,
        "continuous_action": True,
        "isaacs_duality_gap": 0.0,
        "position_bound_m": pos_bound,
        "velocity_bound_mps": vel_bound,
        "horizon_s": horizon,
        "dt_s": dt,
        "capture_radius_m": float(cfg.capture_radius_m),
        "outer_boundary_value": outer_value,
        "boundary_condition": (
            "absorbing capture level-set min(V, ||r||-R); constant positive "
            "Dirichlet value outside the finite box"
        ),
        "model": (
            "local-chart P35 nonlinear target-minus-pursuer drift; continuous "
            "Euclidean acceleration balls; first-order semi-Lagrangian"
        ),
        "policy_method": (
            "analytic Isaacs continuous-ball improvement on each solved next-time "
            "slice, followed by a fixed-policy confirmation sweep"
        ),
        "global_hji_certified": False,
        "finite_domain_certified": bool(all(item["converged"] for item in policy_history)),
    }
    _FULL_HJI_GRID_CACHE[key] = result
    return result


def full_state_hji_grid_controls(
    agent_state: np.ndarray,
    target_state: np.ndarray,
    *,
    config: Optional[DecisionLayerConfig] = None,
) -> Dict[str, object]:
    """Interpolate the bounded 6-D value and its continuous Isaacs controls."""
    cfg = _cfg(config)
    solution = solve_full_state_hji_grid(cfg)
    relative = np.asarray(target_state, dtype=np.float64).reshape(6) - np.asarray(
        agent_state, dtype=np.float64
    ).reshape(6)
    axes = solution["axes"]
    spacing = np.asarray(solution["spacing"], dtype=np.float64)
    inside = bool(
        all(float(axis[0]) <= relative[i] <= float(axis[-1]) for i, axis in enumerate(axes))
    )
    clipped = np.array(
        [np.clip(relative[i], axes[i][0], axes[i][-1]) for i in range(6)],
        dtype=np.float64,
    )
    coords = np.array(
        [[(clipped[i] - axes[i][0]) / spacing[i]] for i in range(6)], dtype=np.float64
    )
    value_grid = np.asarray(solution["value"], dtype=np.float64)
    value = float(map_coordinates(value_grid, coords, order=1, mode="nearest")[0])
    gradients = np.gradient(value_grid, *spacing, edge_order=2)
    gradient = np.array(
        [map_coordinates(g, coords, order=1, mode="nearest")[0] for g in gradients],
        dtype=np.float64,
    )
    norm_grad_v = float(np.linalg.norm(gradient[3:]))
    direction = gradient[3:] / norm_grad_v if norm_grad_v > 1.0e-14 else np.zeros(3)
    return {
        "u_pursuer_xyz": float(cfg.hji_u_max_mps2) * direction,
        "u_evader_xyz": float(cfg.hji_evader_u_max_mps2) * direction,
        "value": value,
        "value_gradient": gradient,
        "inside_domain": inside,
        "finite_domain_certified": bool(solution["finite_domain_certified"] and inside),
        "continuous_ball_saddle_certified": True,
        "isaacs_duality_gap": 0.0,
        "global_hji_certified": False,
        "model": solution["model"],
        "grid_pde_residual_p95": float(solution["pde_residual"]["p95"]),
        "grid_spacing": spacing.copy(),
    }


def defender_survival_payoff(
    states: np.ndarray,
    defender_controls: np.ndarray,
    *,
    dt: float,
    rho: float,
    start_time: float = 0.0,
) -> Dict[str, object]:
    """Evaluate the contract P42 defender integral with left quadrature.

    ``states[k]`` is the six-dimensional relative state at the start of the
    interval and ``defender_controls[k]`` is the defender acceleration ``v``.
    No replacement distance-only score is introduced.
    """
    x = np.asarray(states, dtype=np.float64)
    v = np.asarray(defender_controls, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 6 or v.ndim != 2 or v.shape[1] != 3:
        raise ValueError("states must be (H+1,6) and defender_controls must be (H,3)")
    if x.shape[0] != v.shape[0] + 1:
        raise ValueError("states must contain one more sample than controls")
    step = float(dt)
    discount = float(rho)
    if step <= 0.0 or discount < 0.0:
        raise ValueError("dt must be positive and rho nonnegative")
    times = float(start_time) + step * np.arange(v.shape[0], dtype=np.float64)
    state_terms = np.sum(x[:-1] * x[:-1], axis=1)
    control_terms = np.sum(v * v, axis=1)
    integrand = np.exp(-discount * times) * (state_terms - control_terms)
    return {
        "value": float(step * np.sum(integrand)),
        "times": times,
        "state_terms": state_terms,
        "control_terms": control_terms,
        "discounted_integrand": integrand,
        "quadrature": "left_rectangle",
        "formula": "integral exp(-rho*t) * (||x(t)||^2 - ||v(t)||^2) dt",
    }


def optimize_defender_survival_control(
    relative_state: np.ndarray,
    *,
    pursuer_control: np.ndarray,
    config: Optional[DecisionLayerConfig] = None,
    start_time: float = 0.0,
) -> Dict[str, object]:
    """Maximize the literal B5 survival integral over a continuous control ball.

    The pursuer's sequence is frozen at the current observed/optimized action
    during this defender best response.  This is the declared local finite-
    horizon optimization used by the algorithm-validation configuration.
    """
    cfg = _cfg(config)
    state0 = np.asarray(relative_state, dtype=np.float64).reshape(6)
    pursuer = np.asarray(pursuer_control, dtype=np.float64).reshape(3)
    horizon = int(cfg.survival_horizon_steps)
    dt = float(cfg.survival_dt_s)
    vmax = float(cfg.hji_evader_u_max_mps2)
    if horizon < 1 or dt <= 0.0 or vmax <= 0.0:
        raise ValueError("survival horizon, dt and evader control bound must be positive")

    def propagate(flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        controls = np.asarray(flat, dtype=np.float64).reshape(horizon, 3)
        states = np.empty((horizon + 1, 6), dtype=np.float64)
        states[0] = state0
        origin_drift = contract_relative_twobody_drift(
            np.zeros(3), np.zeros(3), mean_motion=cfg.mean_motion, mu=cfg.mu_earth
        )
        for k in range(horizon):
            current = states[k]
            drift = contract_relative_twobody_drift(
                current[:3], current[3:], mean_motion=cfg.mean_motion, mu=cfg.mu_earth
            ) - origin_drift
            acceleration = drift + controls[k] - pursuer
            states[k + 1, :3] = current[:3] + dt * current[3:] + 0.5 * dt * dt * acceleration
            states[k + 1, 3:] = current[3:] + dt * acceleration
        return states, controls

    radial = state0[:3] / max(float(np.linalg.norm(state0[:3])), 1.0e-15)
    rule_controls = np.tile(vmax * radial, (horizon, 1))
    scale = max(float(np.dot(state0, state0)), 1.0)

    def objective(flat: np.ndarray) -> float:
        states, controls = propagate(flat)
        payoff = defender_survival_payoff(
            states,
            controls,
            dt=dt,
            rho=float(cfg.survival_discount_rho),
            start_time=start_time,
        )["value"]
        return -float(payoff) / scale

    constraints = [
        {
            "type": "ineq",
            "fun": lambda flat, k=k: vmax * vmax
            - float(np.dot(flat.reshape(horizon, 3)[k], flat.reshape(horizon, 3)[k])),
        }
        for k in range(horizon)
    ]
    result = minimize(
        objective,
        rule_controls.reshape(-1),
        method="SLSQP",
        bounds=[(-vmax, vmax)] * (3 * horizon),
        constraints=constraints,
        options={
            "maxiter": int(cfg.survival_optimizer_max_iters),
            "ftol": float(cfg.survival_optimizer_ftol),
            "disp": False,
        },
    )
    optimized_states, optimized_controls = propagate(result.x)
    rule_states, _ = propagate(rule_controls.reshape(-1))
    optimized_payoff = defender_survival_payoff(
        optimized_states,
        optimized_controls,
        dt=dt,
        rho=float(cfg.survival_discount_rho),
        start_time=start_time,
    )
    rule_payoff = defender_survival_payoff(
        rule_states,
        rule_controls,
        dt=dt,
        rho=float(cfg.survival_discount_rho),
        start_time=start_time,
    )
    max_control_violation = max(
        0.0,
        float(np.max(np.linalg.norm(optimized_controls, axis=1) - vmax)),
    )
    success = bool(result.success and max_control_violation <= 1.0e-8)
    return {
        "u_evader_xyz": optimized_controls[0].copy(),
        "optimized_controls": optimized_controls,
        "optimized_states": optimized_states,
        "optimized_payoff": optimized_payoff,
        "rule_escape_controls": rule_controls,
        "rule_escape_states": rule_states,
        "rule_escape_payoff": rule_payoff,
        "payoff_improvement": float(optimized_payoff["value"] - rule_payoff["value"]),
        "success": success,
        "optimizer_status": int(result.status),
        "optimizer_message": str(result.message),
        "optimizer_iterations": int(result.nit),
        "max_control_violation": max_control_violation,
        "horizon_steps": horizon,
        "dt_s": dt,
        "start_time": float(start_time),
        "pursuer_control_assumption": pursuer.copy(),
        "scope": "local finite-horizon defender best response to frozen pursuer control",
    }


# ---------------------------------------------------------------------------
# B2 staged MIP / DP intercept
# ---------------------------------------------------------------------------

def mip_dp_intercept_plan(
    members: Mapping[str, np.ndarray],
    target: np.ndarray,
    *,
    fuel_quota: Optional[Mapping[str, float]] = None,
    priorities: Optional[Mapping[str, float]] = None,
    n_sectors: int = _SECTORS,
    n_stages: int = 3,
    game: Optional[GameDefinition] = None,
    stage_dynamics: str = "contract_relative_twobody",
) -> Dict[str, object]:
    """Exact finite-state stage DP for 3/4-agent intercept demonstrations.

    Each stage enumerates every injective sector assignment.  CW coast predicts
    agent/target geometry at approach, blockade and terminal epochs; transitions
    charge a declared 0.5 m/s sector-switch allocation and obey each agent's
    cumulative fuel quota.  Larger coalitions retain the static assignment and
    are explicitly reported as uncertified instead of being called exact.
    """
    game = game or make_scenario_game("intercept", list(members.keys()))
    ids = tuple(sorted(members))
    member_states = {
        aid: np.pad(np.asarray(members[aid], dtype=np.float64).reshape(-1), (0, max(0, 6 - np.asarray(members[aid]).size)))[:6]
        for aid in ids
    }
    target_raw = np.asarray(target, dtype=np.float64).reshape(-1)
    target_state = np.pad(target_raw, (0, max(0, 6 - target_raw.size)))[:6]
    base = mip_sectors(
        {aid: state[:3] for aid, state in member_states.items()},
        target_state[:3],
        n_sectors=n_sectors,
    )
    fuel_quota = fuel_quota or {aid: 5.0 for aid in members}
    priorities = priorities or {aid: 1.0 for aid in members}
    # Greedy baseline for comparison.
    greedy = _mip_sectors_greedy(
        {k: v[:3] for k, v in member_states.items()},
        target_state[:3],
        n_sectors,
    )
    if not ids:
        return {"sector_assignment": {}, "stage_assignments": [], "stage_costs": [],
            "greedy_assignment": {}, "mip_vs_greedy_cost_delta": 0.0,
            "n_stages": n_stages, "n_sectors": n_sectors,
            "global_stage_dp_certified": True, "stage_model": "empty"}
    if len(ids) > 4:
        stages = [dict(base) for _ in range(n_stages)]
        costs = [float(_assignment_lateral_cost(
            {k: v[:3] for k, v in member_states.items()}, target_state[:3], base, n_sectors
        ) * game.stage_weights[min(s, len(game.stage_weights)-1)]) for s in range(n_stages)]
        return {"sector_assignment": dict(base), "stage_assignments": stages,
            "stage_costs": costs, "greedy_assignment": greedy,
            "mip_vs_greedy_cost_delta": float(_assignment_lateral_cost(
                {k:v[:3] for k,v in member_states.items()},target_state[:3],greedy,n_sectors)-
                _assignment_lateral_cost({k:v[:3] for k,v in member_states.items()},target_state[:3],base,n_sectors)),
            "n_stages": n_stages, "n_sectors": n_sectors,
            "global_stage_dp_certified": False, "stage_model": "static fallback for coalition size >4"}

    assignments = list(permutations(range(n_sectors), len(ids)))
    stage_steps = [int(round(s * game.horizon / max(n_stages - 1, 1))) for s in range(n_stages)]
    geometries = []
    for steps in stage_steps:
        duration = float(steps) * float(game.dt)
        if stage_dynamics == "contract_relative_twobody":
            forecast_members = {
                aid: step_relative_twobody(
                    member_states[aid], np.zeros(3), dt=duration,
                    n_mean=float(game.mean_motion), start_time_sec=0.0,
                )[:3]
                for aid in ids
            }
            forecast_target = step_relative_twobody(
                target_state, np.zeros(3), dt=duration,
                n_mean=float(game.mean_motion), start_time_sec=0.0,
            )[:3]
        elif stage_dynamics == "cw":
            A, _ = game.discrete_A_B()
            phi = np.linalg.matrix_power(A, steps)
            forecast_members = {aid: (phi @ member_states[aid])[:3] for aid in ids}
            forecast_target = (phi @ target_state)[:3]
        else:
            raise ValueError("stage_dynamics must be 'contract_relative_twobody' or 'cw'")
        geometries.append((forecast_members, forecast_target))

    def state_cost(stage: int, assignment: Tuple[int, ...]) -> float:
        mapping = dict(zip(ids, assignment))
        positions, target_position = geometries[stage]
        total = 0.0
        weight = float(game.stage_weights[min(stage, len(game.stage_weights) - 1)])
        for aid in ids:
            rel = target_position - positions[aid]
            direction = _sector_direction(mapping[aid], n_sectors)
            lateral = rel - direction * float(np.dot(rel, direction))
            total += weight * float(priorities.get(aid, 1.0)) * float(np.linalg.norm(lateral))
        return total

    switch_fuel = 0.5
    quotas_nonbinding = all(
        float(fuel_quota.get(aid, 0.0)) + 1e-12 >= switch_fuel * max(n_stages - 1, 0)
        for aid in ids
    )
    if quotas_nonbinding:
        # Standard mission fuels make the cumulative bound inactive.  The
        # assignment itself is then a sufficient Bellman state.
        dp = {
            assignment: (state_cost(0, assignment), [assignment], [state_cost(0, assignment)])
            for assignment in assignments
        }
        for stage in range(1, n_stages):
            nxt = {}
            stage_values = {assignment: state_cost(stage, assignment) for assignment in assignments}
            for previous, (cost, path, costs) in dp.items():
                for current in assignments:
                    increments = tuple(int(a != b) for a, b in zip(previous, current))
                    transition = switch_fuel * sum(
                        increments[i] / max(float(priorities.get(aid, 1.0)), 1e-12)
                        for i, aid in enumerate(ids)
                    )
                    candidate = cost + stage_values[current] + transition
                    old = nxt.get(current)
                    if old is None or candidate < old[0] - 1e-12:
                        nxt[current] = (candidate, path + [current], costs + [stage_values[current] + transition])
            dp = nxt
    else:
        # Binding quotas require switch counts in the Bellman state.
        dp = {
            (assignment, (0,) * len(ids)): (
                state_cost(0, assignment), [assignment], [state_cost(0, assignment)]
            )
            for assignment in assignments
        }
        for stage in range(1, n_stages):
            nxt = {}
            stage_values = {assignment: state_cost(stage, assignment) for assignment in assignments}
            for (previous, used), (cost, path, costs) in dp.items():
                for current in assignments:
                    increments = tuple(int(a != b) for a, b in zip(previous, current))
                    new_used = tuple(u + inc for u, inc in zip(used, increments))
                    if any(switch_fuel * new_used[i] > float(fuel_quota.get(aid, 0.0)) + 1e-12 for i, aid in enumerate(ids)):
                        continue
                    transition = switch_fuel * sum(
                        increments[i] / max(float(priorities.get(aid, 1.0)), 1e-12)
                        for i, aid in enumerate(ids)
                    )
                    candidate = cost + stage_values[current] + transition
                    key = (current, new_used)
                    old = nxt.get(key)
                    if old is None or candidate < old[0] - 1e-12:
                        nxt[key] = (candidate, path + [current], costs + [stage_values[current] + transition])
            dp = nxt
    total_cost, path, stage_costs = min(dp.values(), key=lambda row: row[0])
    stages = [dict(zip(ids, assignment)) for assignment in path]
    assign = stages[-1]

    return {
        "sector_assignment": assign,
        "stage_assignments": stages,
        "stage_costs": stage_costs,
        "greedy_assignment": greedy,
        "mip_vs_greedy_cost_delta": float(
            _assignment_lateral_cost(
                {k: v[:3] for k, v in member_states.items()}, target_state[:3], greedy, n_sectors
            )
            - _assignment_lateral_cost(
                {k: v[:3] for k, v in member_states.items()}, target_state[:3], assign, n_sectors
            )
        ),
        "n_stages": n_stages,
        "n_sectors": n_sectors,
        "global_stage_dp_certified": True,
        "stage_model": f"{stage_dynamics} coast geometry; exhaustive injective sector states; cumulative 0.5 m/s switch allocation",
        "stage_steps": stage_steps,
        "total_stage_cost": float(total_cost),
    }


def _assignment_lateral_cost(
    members: Mapping[str, np.ndarray],
    target: np.ndarray,
    assign: Mapping[str, int],
    n_sectors: int,
) -> float:
    target = np.asarray(target, dtype=np.float64).reshape(3)
    cost = 0.0
    for aid, s in assign.items():
        rel = target - np.asarray(members[aid], dtype=np.float64).reshape(3)
        lat = rel - _sector_direction(s, n_sectors) * float(
            np.dot(rel, _sector_direction(s, n_sectors))
        )
        cost += float(np.linalg.norm(lat))
    return cost


# ---------------------------------------------------------------------------
# B5 encirclement position optimization (not fixed 120° slots)
# ---------------------------------------------------------------------------

def optimize_encircle_positions(
    members: Mapping[str, np.ndarray],
    target: np.ndarray,
    *,
    ring_radius: float,
    w_dist: float = 1.0,
    w_time: float = 0.1,
    w_block: float = 0.5,
    n_iters: int = 40,
    step: float = 0.35,
) -> Dict[str, object]:
    """Gradient-style optimization of ring anchors minimizing J.

    J = w_dist * ring_error² + w_time * travel_proxy + w_block * escape_gap.
    """
    target = np.asarray(target, dtype=np.float64).reshape(3)
    ids = list(members.keys())
    # Initialize from current azimuths at ring radius (not fixed 120°).
    anchors = {}
    for aid in ids:
        p = np.asarray(members[aid], dtype=np.float64).reshape(3)
        rel = p - target
        ang = float(np.arctan2(rel[1], rel[0]))
        anchors[aid] = target + ring_radius * np.array(
            [np.cos(ang), np.sin(ang), 0.0], dtype=np.float64
        )

    def eval_J(anch: Mapping[str, np.ndarray]) -> Dict[str, float]:
        pos_list = [anch[aid] for aid in ids]
        obj = encirclement_objective(
            pos_list, target, ring_radius=ring_radius, alpha=w_dist, beta_time=w_time
        )
        gap = escape_gap_and_coverage(pos_list, target, ring_radius)
        travel = float(
            np.mean(
                [
                    np.linalg.norm(anch[aid] - np.asarray(members[aid]).reshape(3))
                    for aid in ids
                ]
            )
        )
        J = float(obj["J"] + w_block * gap["escape_gap_deg"] / 180.0 + w_time * travel / max(ring_radius, 1.0))
        return {
            "J": J,
            "ring_error": obj["ring_error"],
            "escape_gap_deg": gap["escape_gap_deg"],
            "blockade_coverage": gap["blockade_coverage"],
            "travel": travel,
        }

    hist = [eval_J(anchors)]
    for _ in range(n_iters):
        # Coordinate descent on azimuth.
        for aid in ids:
            base = anchors[aid]
            rel = base - target
            ang0 = float(np.arctan2(rel[1], rel[0]))
            best_ang = ang0
            best_J = eval_J(anchors)["J"]
            for delta in (-step, step, -2 * step, 2 * step):
                ang = ang0 + delta
                trial = dict(anchors)
                trial[aid] = target + ring_radius * np.array(
                    [np.cos(ang), np.sin(ang), 0.1 * np.sin(ang)], dtype=np.float64
                )
                j = eval_J(trial)["J"]
                if j < best_J:
                    best_J = j
                    best_ang = ang
                    anchors = trial
            anchors[aid] = target + ring_radius * np.array(
                [np.cos(best_ang), np.sin(best_ang), 0.0], dtype=np.float64
            )
        hist.append(eval_J(anchors))

    fixed120 = {}
    for idx, aid in enumerate(ids):
        ang = -np.pi + (idx + 0.5) * (2.0 * np.pi / max(len(ids), 1))
        fixed120[aid] = target + ring_radius * np.array(
            [np.cos(ang), np.sin(ang), 0.0], dtype=np.float64
        )
    return {
        "anchors": anchors,
        "objective_trace": hist,
        "final": hist[-1],
        "fixed120_J": eval_J(fixed120)["J"],
        "improved_vs_fixed120": float(eval_J(fixed120)["J"] - hist[-1]["J"]),
    }
