"""Frozen physical T_go → velocity tracking scale (opt-in objective versions).

Historical ``stage_tgo_velocity_v1`` (C2 2026-10-13): ``q_v = q_p * T_go^2`` with
zero-speed → horizon·dt fallback (near-distance T_go=0 can erase velocity cost).

This-round ``stage_tgo_qv_floor_v1``: ``q_v = max(q_v0, q_p * T_go^2)`` so the
configured baseline velocity coefficient is a hard floor; wait / hold / arrive /
zero relative closing rate keep the baseline weight (no division by zero).
Closing rate is the behavior relative speed, never target absolute velocity.

Default ``legacy_v1`` / ``stage_target_v1`` paths never call this module for weights.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

import numpy as np

# Historical C2 (archived evidence under capture_cost_scale_c2_20261013).
OBJECTIVE_VERSION_C2 = "stage_tgo_velocity_v1"
# This round: floor against baseline q_v0.
OBJECTIVE_VERSION = "stage_tgo_qv_floor_v1"
OBJECTIVE_VERSIONS = frozenset({OBJECTIVE_VERSION_C2, OBJECTIVE_VERSION})

D_MIN_M = 1.0
V_MIN_MPS = 1.0e-3
WAIT_PHASES = frozenset({"wait", "hold", "standby", "waiting_wave"})
ARRIVE_PHASES = frozenset({"arrive", "arrived", "at_waypoint", "to_point"})


def pos_scale(safety_distance: float) -> float:
    return max(500.0, 4.0 * float(safety_distance))


def vel_scale(max_impulse: float, dt: float) -> float:
    return max(1.0, float(max_impulse) / max(float(dt), 1.0))


def _relative_closing_speed_mps(diag: Mapping[str, Any]) -> float:
    """Behavior relative closing rate only — never ||desired_closing_velocity||."""
    if diag.get("desired_closing_speed_mps") is not None:
        return float(diag["desired_closing_speed_mps"])
    # Last-resort: LOS component of (desired_closing − target_motion) if both present.
    closing = diag.get("desired_closing_velocity")
    motion = diag.get("target_motion_velocity")
    if closing is None:
        return 0.0
    closing = np.asarray(closing, dtype=np.float64).reshape(3)
    if motion is not None:
        rel = closing - np.asarray(motion, dtype=np.float64).reshape(3)
        return float(np.linalg.norm(rel))
    # Without motion separation, refuse absolute-velocity mix: treat as unknown.
    return 0.0


def tgo_from_diagnostics(
    diag: Mapping[str, Any] | None,
    *,
    horizon: int,
    dt: float,
    objective_version: str = OBJECTIVE_VERSION,
) -> dict:
    """Return frozen T_go bookkeeping for one player at solve time."""
    d = dict(diag or {})
    source = str(d.get("reference_source") or "")
    phase = str(d.get("strategy_phase") or d.get("phase") or "").lower()
    d_wp = float(d.get("waypoint_distance_m") or 0.0)
    v_des = _relative_closing_speed_mps(d)
    floor = str(objective_version) == OBJECTIVE_VERSION

    if source == "behavior_seed_wait_or_hold" or phase in WAIT_PHASES:
        return {
            "mode": "baseline_config_velocity_track_w",
            "T_go_s": None,
            "d_wp_m": d_wp,
            "v_des_mps": v_des,
            "reason": "wait_or_hold",
        }
    if phase in ARRIVE_PHASES or (floor and d_wp < D_MIN_M):
        return {
            "mode": "baseline_config_velocity_track_w",
            "T_go_s": None,
            "d_wp_m": d_wp,
            "v_des_mps": v_des,
            "reason": "arrive_or_near_waypoint",
        }
    if d_wp < D_MIN_M:
        # Historical C2: T_go=0 (velocity cost can vanish without floor).
        return {
            "mode": "tgo",
            "T_go_s": 0.0,
            "d_wp_m": d_wp,
            "v_des_mps": v_des,
            "reason": "zero_distance",
        }
    if v_des < V_MIN_MPS:
        if floor:
            return {
                "mode": "baseline_config_velocity_track_w",
                "T_go_s": None,
                "d_wp_m": d_wp,
                "v_des_mps": v_des,
                "reason": "zero_closing_rate_baseline",
            }
        return {
            "mode": "tgo",
            "T_go_s": float(horizon) * float(dt),
            "d_wp_m": d_wp,
            "v_des_mps": v_des,
            "reason": "zero_speed_fallback_horizon_dt",
        }
    return {
        "mode": "tgo",
        "T_go_s": float(d_wp) / float(v_des),
        "d_wp_m": d_wp,
        "v_des_mps": v_des,
        "reason": "nominal_d_over_v_rel",
    }


def velocity_track_w_eff(
    *,
    track_w: float,
    safety_distance: float,
    max_impulse: float,
    dt: float,
    tgo: Mapping[str, Any],
    baseline_velocity_track_w: float,
    objective_version: str = OBJECTIVE_VERSION,
) -> Tuple[float, dict]:
    """Map T_go bookkeeping to the scalar used like ``game.velocity_track_w``."""
    ps = pos_scale(safety_distance)
    vs = vel_scale(max_impulse, dt)
    pos_coeff = float(track_w) / ps ** 2
    q_v0 = float(baseline_velocity_track_w) / vs ** 2
    out = {
        "pos_scale": ps,
        "vel_scale": vs,
        "pos_error_coeff": pos_coeff,
        "baseline_velocity_error_coeff": q_v0,
        "objective_version": str(objective_version),
        **dict(tgo),
    }
    if tgo.get("mode") == "baseline_config_velocity_track_w":
        w = float(baseline_velocity_track_w)
        out["velocity_error_coeff"] = q_v0
        out["velocity_track_w_eff"] = w
        out["floor_applied"] = False
        return w, out
    t_go = float(tgo["T_go_s"])
    vel_coeff_raw = pos_coeff * t_go ** 2
    if str(objective_version) == OBJECTIVE_VERSION:
        vel_coeff = max(q_v0, vel_coeff_raw)
        out["floor_applied"] = bool(vel_coeff_raw < q_v0)
    else:
        vel_coeff = vel_coeff_raw
        out["floor_applied"] = False
    out["velocity_error_coeff_raw"] = vel_coeff_raw
    w = vel_coeff * vs ** 2
    out["velocity_error_coeff"] = vel_coeff
    out["velocity_track_w_eff"] = w
    return w, out


def player_velocity_track_w(game, player) -> float:
    """Effective velocity weight for a player (override or game default)."""
    override = getattr(player, "velocity_track_w", None)
    if override is not None:
        return float(override)
    return float(game.velocity_track_w)


__all__ = [
    "OBJECTIVE_VERSION",
    "OBJECTIVE_VERSION_C2",
    "OBJECTIVE_VERSIONS",
    "D_MIN_M",
    "V_MIN_MPS",
    "tgo_from_diagnostics",
    "velocity_track_w_eff",
    "player_velocity_track_w",
    "pos_scale",
    "vel_scale",
]
