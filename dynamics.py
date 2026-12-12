"""Orbital relative dynamics solvers for OrbitalFormer-10v10.

Provides:
1. OrbitalCWSolver: Vectorized 3D Hill-CW two-impulse solver supporting both
   intercept (Delta-v1 only) and rendezvous (Delta-v1 + Delta-v2 via
   `include_arrival_dv=True`), plus optional fuel safety margin.
2. NonlinearTwoBodyJ2Solver: High-fidelity nonlinear Keplerian two-body + J2
   zonal harmonic perturbation propagator (ECI <-> LVLH RK4) with shooting
   refinement initialized from CW, used for cross-fidelity verification and
   high-precision deployment inference.
3. apply_domain_randomization: Injects bounded (T, dv) perturbation mismatch
   during CW training so the learned policy is robust to nonlinear/J2 drift.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


MU_EARTH = 3.986004418e14     # m^3 / s^2
R_EARTH = 6378137.0           # m
J2_EARTH = 1.08262668e-3


@dataclass
class CWConfig:
    mean_motion: float = 0.001108      # rad/s (LEO ~6870 km semi-major axis)
    t_min: float = 200.0               # s
    t_max: float = 3600.0              # s
    num_grid: int = 35
    max_accel: float | None = 0.01     # m/s^2 equivalent acceleration bound
    include_arrival_dv: bool = False   # False=intercept (dv1), True=rendezvous (dv1+dv2)
    fuel_safety_margin: float = 0.0    # e.g. 0.05 reserves 5% fuel margin
    singular_tol: float = 1e-3


class OrbitalCWSolver:
    """Fast vectorized Hill-CW two-impulse minimum-time / fuel transfer solver."""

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

        phi_vr = np.zeros((G, 3, 3), dtype=np.float64)
        phi_vr[:, 0, 0] = 3.0 * n * s
        phi_vr[:, 1, 0] = 6.0 * n * (c - 1.0)
        phi_vr[:, 2, 2] = -n * s

        phi_vv = np.zeros((G, 3, 3), dtype=np.float64)
        phi_vv[:, 0, 0] = c
        phi_vv[:, 0, 1] = 2.0 * s
        phi_vv[:, 1, 0] = -2.0 * s
        phi_vv[:, 1, 1] = 4.0 * c - 3.0
        phi_vv[:, 2, 2] = c

        det = np.linalg.det(phi_rv) * (n ** 3)
        valid = np.abs(det) > self.cfg.singular_tol
        self.t_valid = t[valid]
        self.phi_rr = phi_rr[valid]
        self.phi_rv = phi_rv[valid]
        self.phi_vr = phi_vr[valid]
        self.phi_vv = phi_vv[valid]
        self.phi_rv_inv = np.linalg.inv(self.phi_rv)

    def propagate_free_full(self, pos: np.ndarray, vel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Propagate (K, 3) pos & vel over valid time grid -> (r_t, v_t) each (K, Gv, 3)."""
        r_t = (
            np.einsum("gij,kj->kgi", self.phi_rr, pos)
            + np.einsum("gij,kj->kgi", self.phi_rv, vel)
        )
        v_t = (
            np.einsum("gij,kj->kgi", self.phi_vr, pos)
            + np.einsum("gij,kj->kgi", self.phi_vv, vel)
        )
        return r_t, v_t

    def solve_all_pairs(
        self,
        red_pos: np.ndarray,   # (N, 3)
        red_vel: np.ndarray,   # (N, 3)
        red_fuel: np.ndarray,  # (N,)
        hvt_pos: np.ndarray,   # (M, 3)
        hvt_vel: np.ndarray,   # (M, 3)
    ) -> dict[str, np.ndarray]:
        """Compute full (N, M) orbital transfer & kinematic matrices under Hill-CW."""
        N, M = red_pos.shape[0], hvt_pos.shape[0]
        r_hvt_t, v_hvt_t = self.propagate_free_full(hvt_pos, hvt_vel)  # (M, Gv, 3)
        r_red_free = np.einsum("gij,nj->ngi", self.phi_rr, red_pos)    # (N, Gv, 3)
        delta_r = r_hvt_t[None, :, :, :] - r_red_free[:, None, :, :]   # (N, M, Gv, 3)
        v0_req = np.einsum("gij,nmgj->nmgi", self.phi_rv_inv, delta_r) # (N, M, Gv, 3)
        dv1 = np.linalg.norm(v0_req - red_vel[:, None, None, :], axis=-1)

        if self.cfg.include_arrival_dv:
            v_arr = (
                np.einsum("gij,nj->ngi", self.phi_vr, red_pos)[:, None, :, :]
                + np.einsum("gij,nmgj->nmgi", self.phi_vv, v0_req)
            )
            dv2 = np.linalg.norm(v_hvt_t[None, :, :, :] - v_arr, axis=-1)
            dv = dv1 + dv2
        else:
            dv = dv1

        eff_fuel = red_fuel * (1.0 - self.cfg.fuel_safety_margin)
        feasible = dv <= eff_fuel[:, None, None]
        if self.cfg.max_accel is not None:
            feasible &= dv <= (self.cfg.max_accel * self.t_valid[None, None, :])

        reachable = feasible.any(axis=-1)
        first_idx = np.argmax(feasible, axis=-1)

        T_min = np.full((N, M), np.inf, dtype=np.float64)
        dv_min = np.full((N, M), np.inf, dtype=np.float64)
        v0_best = np.zeros((N, M, 3), dtype=np.float64)
        ni, mi = np.nonzero(reachable)
        if len(ni) > 0:
            gs = first_idx[ni, mi]
            T_min[ni, mi] = self.t_valid[gs]
            dv_min[ni, mi] = dv[ni, mi, gs]
            v0_best[ni, mi] = v0_req[ni, mi, gs]

        return _pack_kinematics(
            red_pos, red_vel, hvt_pos, hvt_vel, T_min, dv_min, reachable, v0_best
        )


def _pack_kinematics(
    red_pos: np.ndarray,
    red_vel: np.ndarray,
    hvt_pos: np.ndarray,
    hvt_vel: np.ndarray,
    T_min: np.ndarray,
    dv_min: np.ndarray,
    reachable: np.ndarray,
    v0_best: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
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
    out = {
        "T_min": T_min,
        "dv_min": dv_min,
        "reachable": reachable,
        "rel_dist": rel_dist,
        "closing_speed": closing_speed,
        "heading_align": heading_align,
    }
    if v0_best is not None:
        out["v0_best"] = v0_best
    return out


class NonlinearTwoBodyJ2Solver:
    """High-fidelity nonlinear Keplerian Two-Body + J2 relative orbital transfer solver.

    Propagates chief and deputy spacecraft in ECI using RK4 with Earth gravity + J2,
    converts between LVLH and ECI, and refines the CW initial departure velocity via
    2-step differential correction (shooting) to hit the true nonlinear+J2 target state.
    """

    def __init__(self, config: CWConfig | None = None, inclination_deg: float = 51.6, dt_rk4: float = 30.0) -> None:
        self.cfg = config or CWConfig()
        self.cw = OrbitalCWSolver(self.cfg)
        self.inc = np.deg2rad(inclination_deg)
        self.dt_rk4 = dt_rk4
        # Circular chief radius from mean motion n = sqrt(mu / a^3)
        self.a_chief = (MU_EARTH / (self.cfg.mean_motion ** 2)) ** (1.0 / 3.0)
        self.v_chief = np.sqrt(MU_EARTH / self.a_chief)

    @staticmethod
    def _eci_accel(r: np.ndarray) -> np.ndarray:
        """Two-body + J2 acceleration in ECI for shape (..., 3)."""
        r2 = np.sum(r * r, axis=-1, keepdims=True)
        rn = np.sqrt(r2)
        r3 = r2 * rn
        a_grav = -MU_EARTH * r / r3
        z2_r2 = (r[..., 2:3] ** 2) / r2
        fac = 1.5 * J2_EARTH * MU_EARTH * (R_EARTH ** 2) / (r2 * r3)
        a_j2 = np.empty_like(r)
        a_j2[..., 0:1] = -fac * r[..., 0:1] * (1.0 - 5.0 * z2_r2)
        a_j2[..., 1:2] = -fac * r[..., 1:2] * (1.0 - 5.0 * z2_r2)
        a_j2[..., 2:3] = -fac * r[..., 2:3] * (3.0 - 5.0 * z2_r2)
        return a_grav + a_j2

    def _rk4_propagate_batch(self, r0: np.ndarray, v0: np.ndarray, duration: float) -> tuple[np.ndarray, np.ndarray]:
        """RK4 integration of a batch of ECI states (B, 3) over `duration` seconds."""
        n_steps = max(2, int(np.ceil(duration / self.dt_rk4)))
        dt = duration / n_steps
        r = r0.copy()
        v = v0.copy()
        for _ in range(n_steps):
            a1 = self._eci_accel(r)
            k1_r, k1_v = v, a1

            r2 = r + 0.5 * dt * k1_r
            v2 = v + 0.5 * dt * k1_v
            a2 = self._eci_accel(r2)
            k2_r, k2_v = v2, a2

            r3 = r + 0.5 * dt * k2_r
            v3 = v + 0.5 * dt * k2_v
            a3 = self._eci_accel(r3)
            k3_r, k3_v = v3, a3

            r4 = r + dt * k3_r
            v4 = v + dt * k3_v
            a4 = self._eci_accel(r4)
            k4_r, k4_v = v4, a4

            r = r + (dt / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
            v = v + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        return r, v

    def _chief_eci_init(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Initial chief ECI (r_c, v_c) and LVLH-to-ECI rotation matrix R_lvlh2eci."""
        r_c = np.array([self.a_chief, 0.0, 0.0], dtype=np.float64)
        v_c = np.array([0.0, self.v_chief * np.cos(self.inc), self.v_chief * np.sin(self.inc)], dtype=np.float64)
        r_hat = r_c / np.linalg.norm(r_c)
        h_vec = np.cross(r_c, v_c)
        w_hat = h_vec / np.linalg.norm(h_vec)
        s_hat = np.cross(w_hat, r_hat)
        R = np.column_stack([r_hat, s_hat, w_hat])  # columns are x(radial), y(along-track), z(cross-track)
        return r_c, v_c, R

    def _lvlh_to_eci(self, r_rel: np.ndarray, v_rel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r_c, v_c, R = self._chief_eci_init()
        omega_lvlh = np.array([0.0, 0.0, self.cfg.mean_motion], dtype=np.float64)
        r_eci = r_c[None, :] + (R @ r_rel.T).T
        v_rot = v_rel + np.cross(omega_lvlh[None, :], r_rel)
        v_eci = v_c[None, :] + (R @ v_rot.T).T
        return r_eci, v_eci

    def solve_all_pairs(
        self,
        red_pos: np.ndarray,
        red_vel: np.ndarray,
        red_fuel: np.ndarray,
        hvt_pos: np.ndarray,
        hvt_vel: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Compute nonlinear Two-Body + J2 transfer costs via CW-seeded shooting refinement."""
        cw_res = self.cw.solve_all_pairs(red_pos, red_vel, red_fuel, hvt_pos, hvt_vel)
        N, M = red_pos.shape[0], hvt_pos.shape[0]
        T_min = cw_res["T_min"].copy()
        dv_min = np.full((N, M), np.inf, dtype=np.float64)
        reachable = np.zeros((N, M), dtype=bool)

        r_c0, v_c0, R0 = self._chief_eci_init()
        hvt_r0_eci, hvt_v0_eci = self._lvlh_to_eci(hvt_pos, hvt_vel)
        red_r0_eci, red_v0_eci = self._lvlh_to_eci(red_pos, red_vel)

        eff_fuel = red_fuel * (1.0 - self.cfg.fuel_safety_margin)

        # Group reachable pairs by their CW T_min to batch RK4 propagation
        cw_reach = cw_res["reachable"]
        v0_cw_all = cw_res["v0_best"]  # (N, M, 3) in LVLH

        for i in range(N):
            for j in range(M):
                if not cw_reach[i, j]:
                    continue
                tof = float(T_min[i, j])
                # Propagate target HVT under nonlinear Two-Body + J2
                r_tgt_f, v_tgt_f = self._rk4_propagate_batch(
                    hvt_r0_eci[j : j + 1], hvt_v0_eci[j : j + 1], tof
                )
                # Initial departure velocity in ECI from CW seed
                dv1_lvlh = v0_cw_all[i, j] - red_vel[i]
                v_dep_eci = red_v0_eci[i] + R0 @ dv1_lvlh

                # 2-iteration Newton/CW-STM shooting correction in ECI
                # Find closest Phi_rv_inv block for Jacobian approximation in ECI
                g_idx = int(np.argmin(np.abs(self.cw.t_valid - tof)))
                J_inv_eci = R0 @ self.cw.phi_rv_inv[g_idx] @ R0.T

                for _ in range(2):
                    r_red_f, v_red_f = self._rk4_propagate_batch(
                        red_r0_eci[i : i + 1], v_dep_eci[None, :], tof
                    )
                    pos_err = r_tgt_f[0] - r_red_f[0]
                    if np.linalg.norm(pos_err) < 2.0:  # < 2 meters miss
                        break
                    v_dep_eci = v_dep_eci + J_inv_eci @ pos_err

                r_red_f, v_red_f = self._rk4_propagate_batch(
                    red_r0_eci[i : i + 1], v_dep_eci[None, :], tof
                )
                miss_m = float(np.linalg.norm(r_tgt_f[0] - r_red_f[0]))
                dv1 = float(np.linalg.norm(v_dep_eci - red_v0_eci[i]))
                dv2 = float(np.linalg.norm(v_tgt_f[0] - v_red_f[0])) if self.cfg.include_arrival_dv else 0.0
                dv_tot = dv1 + dv2

                acc_ok = True if self.cfg.max_accel is None else (dv_tot <= self.cfg.max_accel * tof)
                if miss_m <= 25.0 and dv_tot <= eff_fuel[i] and acc_ok:
                    reachable[i, j] = True
                    dv_min[i, j] = dv_tot
                else:
                    T_min[i, j] = np.inf

        return _pack_kinematics(red_pos, red_vel, hvt_pos, hvt_vel, T_min, dv_min, reachable)


def apply_domain_randomization(
    phys: dict[str, np.ndarray],
    red_fuel: np.ndarray,
    rng: np.random.Generator,
    time_noise: float = 0.06,
    dv_noise: float = 0.08,
) -> dict[str, np.ndarray]:
    """Perturb CW (T_min, dv_min) to simulate unmodeled J2/nonlinear/drag mismatch during training."""
    out = {k: v.copy() for k, v in phys.items()}
    reach = out["reachable"]
    t_scale = 1.0 + rng.uniform(-time_noise, time_noise, size=reach.shape)
    dv_scale = 1.0 + rng.uniform(-dv_noise, dv_noise, size=reach.shape)
    out["T_min"] = np.where(reach, out["T_min"] * t_scale, np.inf)
    out["dv_min"] = np.where(reach, out["dv_min"] * dv_scale, np.inf)
    # Re-check fuel feasibility under perturbed dv
    still_ok = reach & (out["dv_min"] <= red_fuel[:, None])
    out["reachable"] = still_ok
    out["T_min"] = np.where(still_ok, out["T_min"], np.inf)
    out["dv_min"] = np.where(still_ok, out["dv_min"], np.inf)
    return out
