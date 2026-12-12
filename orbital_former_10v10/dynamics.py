"""Vectorized 3D Hill-Clohessy-Wiltshire (CW) two-impulse transfer solver for 10v10 orbital combat.

Coordinate system: LVLH/RTN (x=radial, y=along-track, z=cross-track),
position in m, velocity in m/s, fuel in cumulative delta-v (m/s).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class CWConfig:
    mean_motion: float = 0.001108   # rad/s (consistent with 10v10 orbital_game)
    t_min: float = 200.0            # s
    t_max: float = 3600.0           # s
    num_grid: int = 35
    max_accel: float = 0.01         # m/s^2 equivalent acceleration cap
    singular_tol: float = 1e-3


class OrbitalCWSolver:
    """Fast precomputed Hill-CW two-impulse minimum-time / fuel transfer solver."""

    def __init__(self, config: CWConfig | None = None) -> None:
        self.cfg = config or CWConfig()
        self.t_grid = np.linspace(self.cfg.t_min, self.cfg.t_max, self.cfg.num_grid)
        self._precompute_stm()

    def _precompute_stm(self) -> None:
        n = self.cfg.mean_motion
        t = self.t_grid
        nt = n * t
        s, c = np.sin(nt), np.cos(nt)
        G = len(t)

        phi_rr = np.zeros((G, 3, 3), dtype=np.float64)
        phi_rr[:, 0, 0] = 4.0 - 3.0 * c
        phi_rr[:, 1, 0] = 6.0 * (s - nt)
        phi_rr[:, 1, 1] = 1.0
        phi_rr[:, 2, 2] = c

        phi_rv = np.zeros((G, 3, 3), dtype=np.float64)
        phi_rv[:, 0, 0] = s / n
        phi_rv[:, 0, 1] = 2.0 * (1.0 - c) / n
        phi_rv[:, 1, 0] = 2.0 * (c - 1.0) / n
        phi_rv[:, 1, 1] = (4.0 * s - 3.0 * nt) / n
        phi_rv[:, 2, 2] = s / n

        det = np.linalg.det(phi_rv) * (n ** 3)
        valid = np.abs(det) > self.cfg.singular_tol
        self.t_valid = t[valid]
        self.phi_rr = phi_rr[valid]
        self.phi_rv = phi_rv[valid]
        self.phi_rv_inv = np.linalg.inv(self.phi_rv)

    def propagate_free(self, pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
        return (
            np.einsum("gij,kj->kgi", self.phi_rr, pos)
            + np.einsum("gij,kj->kgi", self.phi_rv, vel)
        )

    def solve_all_pairs(
        self,
        red_pos: np.ndarray,   # (N, 3)
        red_vel: np.ndarray,   # (N, 3)
        red_fuel: np.ndarray,  # (N,)
        hvt_pos: np.ndarray,   # (M, 3)
        hvt_vel: np.ndarray,   # (M, 3)
    ) -> dict[str, np.ndarray]:
        """Compute full (N, M) orbital transfer & kinematic matrices."""
        N, M = red_pos.shape[0], hvt_pos.shape[0]
        r_hvt_t = self.propagate_free(hvt_pos, hvt_vel)             # (M, Gv, 3)
        r_red_free = np.einsum("gij,nj->ngi", self.phi_rr, red_pos) # (N, Gv, 3)
        delta_r = r_hvt_t[None, :, :, :] - r_red_free[:, None, :, :]
        v0_req = np.einsum("gij,nmgj->nmgi", self.phi_rv_inv, delta_r)
        dv = np.linalg.norm(v0_req - red_vel[:, None, None, :], axis=-1)  # (N, M, Gv)

        feasible = dv <= red_fuel[:, None, None]
        if self.cfg.max_accel is not None:
            feasible &= dv <= (self.cfg.max_accel * self.t_valid[None, None, :])

        reachable = feasible.any(axis=-1)
        first_idx = np.argmax(feasible, axis=-1)

        T_min = np.full((N, M), np.inf, dtype=np.float64)
        dv_min = np.full((N, M), np.inf, dtype=np.float64)
        ni, mi = np.nonzero(reachable)
        if len(ni) > 0:
            gs = first_idx[ni, mi]
            T_min[ni, mi] = self.t_valid[gs]
            dv_min[ni, mi] = dv[ni, mi, gs]

        # Kinematic geometry features
        los = hvt_pos[None, :, :] - red_pos[:, None, :]
        rel_dist = np.linalg.norm(los, axis=-1)
        los_u = los / np.maximum(rel_dist[:, :, None], 1e-6)
        rel_vel = red_vel[:, None, :] - hvt_vel[None, :, :]
        closing_speed = np.sum(rel_vel * los_u, axis=-1)

        vr_n = np.linalg.norm(red_vel, axis=-1)[:, None]
        vh_n = np.linalg.norm(hvt_vel, axis=-1)[None, :]
        heading_align = np.where(
            (vr_n < 1e-4) | (vh_n < 1e-4),
            0.0,
            np.sum(red_vel[:, None, :] * hvt_vel[None, :, :], axis=-1) / np.maximum(vr_n * vh_n, 1e-6),
        )

        return {
            "T_min": T_min,
            "dv_min": dv_min,
            "reachable": reachable,
            "rel_dist": rel_dist,
            "closing_speed": closing_speed,
            "heading_align": heading_align,
        }
