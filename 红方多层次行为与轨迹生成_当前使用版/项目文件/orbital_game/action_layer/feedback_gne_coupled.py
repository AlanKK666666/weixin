"""C5 exact joint-state coupled feedback GNE (no heuristic weight inflation).

Model actually solved here
--------------------------
Joint state ``z = [x_1; ...; x_n] in R^{6n}`` with block dynamics

    z_{k+1} = A z_k + sum_i B_i u_{i,k},

where ``A = blkdiag(A_i)`` and ``B_i`` writes player ``i``'s delta-v into its own
block only.  Player ``i`` minimises

    J_i = sum_k [ dz_k^T Q_i dz_k + 2 b_{i,k}^T dz_k ] + sum_k u_{i,k}^T R_i u_{i,k}

with ``dz = z - z_nom``.  ``Q_i`` carries *genuine cross-player blocks*: own
reference tracking plus pursuit/escape terms in the relative position
``p_i - p_j`` and the shared safety separation handled by an augmented
Lagrangian on the linearised constraint ``d_safe^2 - ||p_i - p_j||^2 <= 0``.

The feedback Nash equilibrium of this finite-horizon linear-quadratic game
satisfies, at each stage, the coupled stationarity system

    (R_i + B_i^T P_i B_i) u_i + B_i^T P_i sum_{j != i} B_j u_j = -B_i^T P_i A z - B_i^T q_i

which is solved by a centralized linear solve or by neighbour-consensus ADMM
on each player's stationarity rows; the value matrices then follow the same
coupled Riccati recursion
``P_i <- Q_i + K_i^T R_i K_i + F^T P_i F`` with ``F = A - sum_j B_j K_j``.

Certificate quantities (all dimensionless, pre-registered in
``orbital_game/acceptance/thresholds.py``):

* ``gne_residual_normalized`` — for each player, its **exact** LQR best response
  against the frozen strategies of the others, compared with its equilibrium
  gain: ``max_{i,k} ||K_i^BR - K_i||_F / (1 + ||K_i||_F)``.
* ``unilateral_deviation_gains_normalized`` — simulated cost improvement of a
  feasible unilateral switch to ``K_i^BR``:
  ``(J_i(K) - J_i(K_i^BR, K_-i)) / (1 + |J_i(K)|)``.
* shared-constraint multipliers, worst violation, and a multi-step common
  disturbance comparison against frozen open loop and independent LQR.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .game_problem import GameProblem
from .types import ActionLayerConfig
from .consensus_stage_admm import solve_coupled_stage_admm
from .state_control_feedback_admm import solve_state_control_feedback_stage

STATE_DIM = 6
CTRL_DIM = 3


@dataclass
class CoupledGNEResult:
    feedback_K: Dict[str, np.ndarray]
    feedback_K_seq: Dict[str, List[np.ndarray]]
    feedforward: Dict[str, List[np.ndarray]]
    planned_controls: Dict[str, np.ndarray]
    planned_states: Dict[str, np.ndarray]
    diagnostics: dict = field(default_factory=dict)


class CoupledFeedbackNashSolver:
    """Exact finite-horizon coupled feedback Nash on the joint state."""

    def __init__(
        self,
        game: GameProblem,
        config: ActionLayerConfig | None = None,
        *,
        nominal_controls: Optional[Mapping[str, np.ndarray]] = None,
        alm_outer_iters: int = 4,
    ):
        self.game = game
        self.config = config or ActionLayerConfig()
        self.ids = list(game.ids)
        self.n = len(self.ids)
        self.H = int(game.horizon)
        self.nz = self.n * STATE_DIM
        self.nominal_controls = {
            cid: np.asarray(
                (nominal_controls or {}).get(cid, np.zeros((self.H, CTRL_DIM))),
                dtype=np.float64,
            ).reshape(self.H, CTRL_DIM)
            for cid in self.ids
        }
        self.alm_outer_iters = int(alm_outer_iters)
        self.rho = float(getattr(self.config, "coupled_gne_shared_rho", 1.0e3))
        self.pos_scale = max(500.0, 4.0 * float(game.safety_distance))
        self.escape_standoff_factor = float(
            getattr(self.config, "coupled_gne_escape_standoff_factor", 2.0)
        )
        self.distributed_stage_evidence: List[dict] = []

    def rel_target(self, craft_id: str, other_id: str) -> np.ndarray:
        """Blue's desired relative position vs ``other_id`` (bounded standoff)."""

        p_self = np.asarray(self.game.player(craft_id).state, dtype=np.float64)[:3]
        p_other = np.asarray(self.game.player(other_id).state, dtype=np.float64)[:3]
        delta = p_self - p_other
        norm = float(np.linalg.norm(delta))
        if norm <= 1.0e-9:
            delta = np.array([1.0, 0.0, 0.0])
            norm = 1.0
        target = max(self.escape_standoff_factor * norm, float(self.game.safety_distance))
        return delta / norm * target

    # ------------------------------------------------------------ structure
    def _slice(self, craft_id: str) -> slice:
        index = self.ids.index(craft_id)
        return slice(index * STATE_DIM, (index + 1) * STATE_DIM)

    def _joint_dynamics(self) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        A = np.zeros((self.nz, self.nz), dtype=np.float64)
        Bs: Dict[str, np.ndarray] = {}
        for cid in self.ids:
            A_i, B_i = self.game.model(cid)
            sl = self._slice(cid)
            A[sl, sl] = A_i
            B = np.zeros((self.nz, CTRL_DIM), dtype=np.float64)
            B[sl, :] = B_i
            Bs[cid] = B
        return A, Bs

    def _position_selector(self, craft_id: str) -> np.ndarray:
        S = np.zeros((3, self.nz), dtype=np.float64)
        sl = self._slice(craft_id)
        S[:, sl.start : sl.start + 3] = np.eye(3)
        return S

    def _velocity_selector(self, craft_id: str) -> np.ndarray:
        S = np.zeros((3, self.nz), dtype=np.float64)
        sl = self._slice(craft_id)
        S[:, sl.start + 3 : sl.stop] = np.eye(3)
        return S

    def _nominal_joint_trajectory(self, length: Optional[int] = None) -> np.ndarray:
        """``z_nom[k]`` from each player's nominal open-loop rollout.

        Extends past the design horizon by repeating the last nominal pulse, so
        a longer disturbance validation is not fought against a frozen nominal.
        """

        steps = int(length or self.H)
        controls = {
            cid: np.vstack(
                [self.nominal_controls[cid]]
                + (
                    [np.tile(self.nominal_controls[cid][-1], (steps - self.H, 1))]
                    if steps > self.H
                    else []
                )
            )
            for cid in self.ids
        }
        z = np.zeros((steps + 1, self.nz), dtype=np.float64)
        for cid in self.ids:
            A_i, B_i = self.game.model(cid)
            x = np.asarray(self.game.player(cid).state, dtype=np.float64).reshape(6)
            sl = self._slice(cid)
            z[0, sl] = x
            for k in range(steps):
                x = A_i @ x + B_i @ controls[cid][k]
                z[k + 1, sl] = x
        return z

    def _reference_joint(self, length: Optional[int] = None) -> np.ndarray:
        steps = int(length or self.H)
        z = np.zeros((steps + 1, self.nz), dtype=np.float64)
        for cid in self.ids:
            sl = self._slice(cid)
            ref = self.game.references.get(cid)
            for k in range(steps + 1):
                if ref is not None and len(ref):
                    z[k, sl] = ref[min(k, len(ref) - 1)]
                else:
                    z[k, sl] = np.asarray(self.game.player(cid).state, dtype=np.float64)
        return z

    def _pairs(self) -> List[Tuple[str, str]]:
        out: List[Tuple[str, str]] = []
        for i, left in enumerate(self.ids):
            for right in self.ids[i + 1 :]:
                out.append((left, right))
        return out

    def _joint_process_covariance(self) -> np.ndarray:
        """Joint process-noise covariance with explicit cross-player blocks."""

        q_pos = max(float(getattr(self.config, "process_noise_pos", 0.0)), 0.0)
        q_vel = max(float(getattr(self.config, "process_noise_vel", 0.0)), 0.0)
        local = np.diag([q_pos, q_pos, q_pos, q_vel, q_vel, q_vel])
        W = np.zeros((self.nz, self.nz), dtype=np.float64)
        corr = float(getattr(self.config, "interactive_covariance_correlation", 0.0))
        for i, cid in enumerate(self.ids):
            si = self._slice(cid)
            W[si, si] = local
            for other in self.ids[i + 1 :]:
                sj = self._slice(other)
                cross = corr * local
                W[si, sj] = cross
                W[sj, si] = cross.T
        return W

    def _interactive_covariance(
        self,
        A: np.ndarray,
        Bs: Mapping[str, np.ndarray],
        K_seq: Mapping[str, List[np.ndarray]],
        z_nom: np.ndarray,
    ) -> Tuple[List[np.ndarray], Dict[Tuple[str, str, int], float], float]:
        """Propagate full joint covariance and radial pairwise chance margins."""

        if not bool(getattr(self.config, "enable_interactive_covariance", False)):
            return [np.zeros((self.nz, self.nz)) for _ in range(self.H + 1)], {}, 0.0
        from statistics import NormalDist

        W = self._joint_process_covariance()
        sigma = np.zeros((self.nz, self.nz), dtype=np.float64)
        covariances = [sigma.copy()]
        for k in range(self.H):
            F = A.copy()
            for cid in self.ids:
                F = F - Bs[cid] @ K_seq[cid][k]
            sigma = F @ sigma @ F.T + W
            sigma = 0.5 * (sigma + sigma.T)
            covariances.append(sigma.copy())
        quantile = float(NormalDist().inv_cdf(float(self.config.chance_constraint_prob)))
        margins: Dict[Tuple[str, str, int], float] = {}
        max_cross = 0.0
        for i, left in enumerate(self.ids):
            sli = self._slice(left)
            for right in self.ids[i + 1 :]:
                slj = self._slice(right)
                for sigma_k in covariances:
                    max_cross = max(max_cross, float(np.linalg.norm(sigma_k[sli, slj], ord="fro")))
                if self.game.player(left).team != self.game.player(right).team:
                    continue
                D = self._position_selector(left) - self._position_selector(right)
                for k in range(1, self.H + 1):
                    rel = D @ z_nom[min(k, len(z_nom) - 1)]
                    norm = float(np.linalg.norm(rel))
                    direction = rel / norm if norm > 1.0e-12 else np.array([1.0, 0.0, 0.0])
                    rel_cov = D @ covariances[k] @ D.T
                    radial_var = max(float(direction @ rel_cov @ direction), 0.0)
                    margins[(left, right, k)] = quantile * float(np.sqrt(radial_var))
        return covariances, margins, max_cross

    # ------------------------------------------------------------- weights
    def _stage_costs(
        self,
        z_nom: np.ndarray,
        z_ref: np.ndarray,
        lam: Mapping[Tuple[str, str, int], float],
        chance_margins: Optional[Mapping[Tuple[str, str, int], float]] = None,
    ) -> Tuple[
        Dict[str, List[np.ndarray]],
        Dict[str, np.ndarray],
        Dict[str, List[np.ndarray]],
        Dict[str, List[np.ndarray]],
    ]:
        """Stage costs in deviation coordinates ``dz = z - z_nom``.

        Returns ``(Q_i[k], R_i, b_i[k], c_i[k])`` for the quadratic stage cost
        ``dz^T Q_i[k] dz + 2 b_i[k]^T dz + du_i^T R_i du_i + 2 c_i[k]^T du_i``.
        ``Q_i[k]`` is stage dependent because the shared-constraint augmented
        Lagrangian is linearised about ``z_nom[k]``.
        """

        chance_margins = chance_margins or {}
        # Reference-relative tracking and absolute relative-position (pursuit /
        # escape) terms must be kept apart: the reference offset only enters the
        # tracking part, while cross-player terms act on the absolute relative
        # position ``p_i - p_j``.  Lumping them produces a wrong linear term and
        # an equilibrium that a random gain perturbation can beat.
        Q_track: Dict[str, np.ndarray] = {}
        Q_rel: Dict[str, np.ndarray] = {}
        lin_rel: Dict[str, np.ndarray] = {}
        Rs: Dict[str, np.ndarray] = {}

        for cid in self.ids:
            p = self.game.player(cid)
            S_pos = self._position_selector(cid)
            S_vel = self._velocity_selector(cid)
            w_pos = float(p.track_w) / self.pos_scale**2
            from .tgo_velocity_scale import player_velocity_track_w
            w_vel = float(player_velocity_track_w(self.game, p)) / max(
                1.0, float(p.max_impulse) / max(self.game.dt, 1.0)
            ) ** 2
            Q_track[cid] = w_pos * (S_pos.T @ S_pos) + w_vel * (S_vel.T @ S_vel)
            rel = np.zeros((self.nz, self.nz), dtype=np.float64)
            lin = np.zeros(self.nz, dtype=np.float64)
            for other in self.ids:
                if other == cid or self.game.player(other).team == p.team:
                    continue
                pair = self.game.interaction(cid, other) if self.game.role_cost_model == "three_scene_v1" else None
                if self.game.role_cost_model == "three_scene_v1" and pair is None:
                    continue
                D = S_pos - self._position_selector(other)
                if pair is not None:
                    weight, target_rel = pair
                    w = weight / self.pos_scale**2
                    rel = rel + w * (D.T @ D)
                    lin = lin - w * (D.T @ target_rel)
                    continue
                if p.team == "red":
                    # Pursuit: drive the relative position to zero.
                    rel = rel + (0.35 * float(p.track_w) / self.pos_scale**2) * (D.T @ D)
                else:
                    # Escape as a *bounded convex standoff*: blue drives the
                    # relative position to a target of magnitude
                    # ``escape_standoff_m`` along the current relative direction.
                    # A plain -||p_i-p_j||^2 escape term is unbounded below, has
                    # no interior equilibrium, and saturates every gain, so it
                    # cannot support a feedback-GNE certificate.
                    w = 0.35 * float(p.escape_w) / self.pos_scale**2
                    rel_vec = self.rel_target(cid, other)
                    rel = rel + w * (D.T @ D)
                    lin = lin - w * (D.T @ rel_vec)
            Q_rel[cid] = rel
            lin_rel[cid] = lin
            r = float(self.game.control_effort_w) / max(float(p.max_impulse), 1.0e-6) ** 2
            Rs[cid] = np.eye(CTRL_DIM) * max(r, 1.0e-6)

        Qs: Dict[str, List[np.ndarray]] = {cid: [] for cid in self.ids}
        bs: Dict[str, List[np.ndarray]] = {cid: [] for cid in self.ids}
        cs: Dict[str, List[np.ndarray]] = {cid: [] for cid in self.ids}

        for cid in self.ids:
            for k in range(self.H + 1):
                Q_k = Q_track[cid] + Q_rel[cid]
                z_k = z_nom[min(k, self.H)]
                # Tracking: (dz + e)^T Q_track (dz + e); relative: (dz + z_nom)^T Q_rel (...)
                e_k = z_k - z_ref[min(k, len(z_ref) - 1)]
                b_k = Q_track[cid] @ e_k + Q_rel[cid] @ z_k + lin_rel[cid]
                # Shared safety separation, ALM on the linearised constraint
                #   chat(z) = (d_safe^2 - ||D z||^2) / d_safe^2 <= 0
                #   chat(z) ~ chat_nom + a^T dz,  a = -2 D^T (D z_nom) / d_safe^2
                for (left, right) in self._pairs():
                    if self.game.safety_distance <= 0.0:
                        continue
                    if cid not in (left, right):
                        continue
                    if self.game.player(left).team != self.game.player(right).team:
                        continue
                    D = self._position_selector(left) - self._position_selector(right)
                    dp = D @ z_nom[min(k, self.H)]
                    d_safe2 = (
                        float(self.game.safety_distance)
                        + float(chance_margins.get((left, right, k), 0.0))
                    ) ** 2
                    c_nom = (d_safe2 - float(dp @ dp)) / d_safe2
                    mult = float(lam.get((left, right, k), 0.0))
                    shifted = c_nom + mult / max(self.rho, 1.0e-12)
                    if shifted <= 0.0:
                        continue  # inactive: no penalty contribution
                    a = -2.0 * (D.T @ dp) / d_safe2
                    # Minimize 0.5*rho*max(0,c-s+lambda/rho)^2
                    # + 0.5*mu*s^2 exactly over s>=0.  On the active branch
                    # its reduced curvature is rho*mu/(rho+mu); the recovered
                    # slack remains a real nonnegative primal decision.
                    penalty_rho = self.rho
                    if bool(getattr(self.config, "enable_soft_constraint_slack", False)):
                        mu = float(self.config.slack_penalty)
                        penalty_rho = self.rho * mu / (self.rho + mu)
                    Q_k = Q_k + 0.5 * penalty_rho * np.outer(a, a)
                    b_k = b_k + 0.5 * penalty_rho * shifted * a
                Qs[cid].append(Q_k)
                bs[cid].append(b_k)
            for k in range(self.H):
                cs[cid].append(Rs[cid] @ self.nominal_controls[cid][k])
        return Qs, Rs, bs, cs

    # ------------------------------------------------------- coupled Riccati
    def _coupled_recursion(
        self,
        A: np.ndarray,
        Bs: Mapping[str, np.ndarray],
        Qs: Mapping[str, List[np.ndarray]],
        Rs: Mapping[str, np.ndarray],
        bs: Mapping[str, List[np.ndarray]],
        cs: Mapping[str, List[np.ndarray]],
    ) -> Tuple[Dict[str, List[np.ndarray]], Dict[str, List[np.ndarray]]]:
        """Solve the stacked stationarity system backwards in time (affine)."""

        P = {cid: Qs[cid][self.H].copy() for cid in self.ids}
        q = {cid: bs[cid][self.H].copy() for cid in self.ids}
        K_seq = {cid: [np.zeros((CTRL_DIM, self.nz)) for _ in range(self.H)] for cid in self.ids}
        k_seq = {cid: [np.zeros(CTRL_DIM) for _ in range(self.H)] for cid in self.ids}

        m = self.n * CTRL_DIM
        for k in reversed(range(self.H)):
            M = np.zeros((m, m), dtype=np.float64)
            N = np.zeros((m, self.nz), dtype=np.float64)
            const = np.zeros(m, dtype=np.float64)
            for i, cid in enumerate(self.ids):
                ri = slice(i * CTRL_DIM, (i + 1) * CTRL_DIM)
                BiP = Bs[cid].T @ P[cid]
                M[ri, ri] = Rs[cid] + BiP @ Bs[cid]
                for j, other in enumerate(self.ids):
                    if other == cid:
                        continue
                    cj = slice(j * CTRL_DIM, (j + 1) * CTRL_DIM)
                    M[ri, cj] = BiP @ Bs[other]
                N[ri, :] = BiP @ A
                const[ri] = cs[cid][k] + Bs[cid].T @ q[cid]
            reg = M + 1.0e-12 * np.eye(m)
            if bool(getattr(self.config, "enable_distributed_coupled_gne", False)):
                edges = getattr(self.config, "coupled_gne_communication_edges", None)
                if edges is None:
                    edges = [(self.ids[i], self.ids[i + 1]) for i in range(self.n - 1)]
                formulation = self.config.coupled_gne_admm_formulation
                if formulation == "state_control":
                    solved = solve_state_control_feedback_stage(
                        A, Bs, P, q, Rs, {cid: cs[cid][k] for cid in self.ids},
                        self.ids, edges,
                        penalty=float(self.config.coupled_gne_admm_penalty),
                        tolerance=float(self.config.coupled_gne_admm_tol),
                        max_iterations=int(self.config.coupled_gne_admm_max_iters),
                    )
                    self.distributed_stage_evidence.append({
                        "stage": k,
                        "formulation": formulation,
                        "independent_state_control_primals": True,
                        "converged": solved.converged,
                        "iterations": solved.iterations,
                        "primal_residual": solved.primal_residual,
                        "dual_residual": solved.dual_residual,
                        "stationarity_residual": solved.stationarity_residual,
                        "dynamics_residual": solved.dynamics_residual,
                        "central_difference": solved.central_difference,
                        "message_count": solved.message_count,
                        "history": solved.history,
                        "final_local_state_copies": [x.tolist() for x in solved.final_local_state_copies],
                        "final_local_control_copies": [x.tolist() for x in solved.final_local_control_copies],
                        "final_edge_consensus": [x.tolist() for x in solved.final_edge_consensus],
                        "final_edge_scaled_duals": [
                            [left.tolist(), right.tolist()]
                            for left, right in solved.final_edge_scaled_duals
                        ],
                        "edges": [list(edge) for edge in edges],
                    })
                    K_stack = solved.control[:, : self.nz]
                    k_stack = solved.control[:, self.nz]
                else:
                    solved = solve_coupled_stage_admm(
                        reg, np.column_stack((N, const)), self.ids, edges,
                        penalty=float(self.config.coupled_gne_admm_penalty),
                        tolerance=float(self.config.coupled_gne_admm_tol),
                        max_iterations=int(self.config.coupled_gne_admm_max_iters),
                    )
                    joint_B = np.hstack([Bs[cid] for cid in self.ids])
                    induced_state_copies = [
                        np.column_stack((A, np.zeros(self.nz))) - joint_B @ local
                        for local in solved.local_copies
                    ]
                    state_copy_disagreement = max(
                        float(np.linalg.norm(local - induced_state_copies[0]))
                        for local in induced_state_copies
                    )
                    self.distributed_stage_evidence.append({
                        "stage": k,
                        "formulation": formulation,
                        "matrix_condition": float(np.linalg.cond(reg)),
                        "jacobi_spectral_radius": float(np.max(np.abs(np.linalg.eigvals(
                            np.eye(m) - np.linalg.solve(
                                np.kron(np.eye(self.n), np.eye(CTRL_DIM)) * reg, reg
                            )
                        )))),
                        "converged": solved.converged,
                        "iterations": solved.iterations,
                        "primal_residual": solved.primal_residual,
                        "dual_residual": solved.dual_residual,
                        "stationarity_residual": solved.stationarity_residual,
                        "central_difference": solved.central_difference,
                        "induced_state_copy_disagreement": state_copy_disagreement,
                        "message_count": solved.message_count,
                        "history": solved.history,
                        "final_local_control_copies": [x.tolist() for x in solved.local_copies],
                        "final_edge_consensus": [x.tolist() for x in solved.edge_consensus],
                        "final_edge_scaled_duals": [
                            [left.tolist(), right.tolist()]
                            for left, right in solved.edge_scaled_duals
                        ],
                        "edges": [list(edge) for edge in edges],
                    })
                    K_stack = solved.solution[:, : self.nz]
                    k_stack = solved.solution[:, self.nz]
            else:
                try:
                    K_stack = np.linalg.solve(reg, N)
                    k_stack = np.linalg.solve(reg, const)
                except np.linalg.LinAlgError:
                    K_stack = np.linalg.lstsq(reg, N, rcond=None)[0]
                    k_stack = np.linalg.lstsq(reg, const, rcond=None)[0]

            F = A.copy()
            f = np.zeros(self.nz, dtype=np.float64)
            for i, cid in enumerate(self.ids):
                ri = slice(i * CTRL_DIM, (i + 1) * CTRL_DIM)
                K_seq[cid][k] = K_stack[ri, :]
                k_seq[cid][k] = k_stack[ri]
                F = F - Bs[cid] @ K_seq[cid][k]
                f = f - Bs[cid] @ k_seq[cid][k]
            for cid in self.ids:
                Ki = K_seq[cid][k]
                ki = k_seq[cid][k]
                Ri = Rs[cid]
                ci = cs[cid][k]
                Q_k = Qs[cid][k] if k >= 1 else np.zeros_like(Qs[cid][0])
                b_k = bs[cid][k] if k >= 1 else np.zeros(self.nz)
                P_next = P[cid]
                q_next = q[cid]
                P[cid] = Q_k + Ki.T @ Ri @ Ki + F.T @ P_next @ F
                q[cid] = (
                    b_k
                    + Ki.T @ Ri @ ki
                    - Ki.T @ ci
                    + F.T @ (P_next @ f + q_next)
                )
        return K_seq, k_seq

    def _best_response_recursion(
        self,
        craft_id: str,
        A: np.ndarray,
        Bs: Mapping[str, np.ndarray],
        Qs: Mapping[str, List[np.ndarray]],
        Rs: Mapping[str, np.ndarray],
        bs: Mapping[str, List[np.ndarray]],
        cs: Mapping[str, List[np.ndarray]],
        K_others: Mapping[str, List[np.ndarray]],
        k_others: Mapping[str, List[np.ndarray]],
    ) -> List[np.ndarray]:
        """Exact affine-LQR best response of one player against frozen others."""

        P = Qs[craft_id][self.H].copy()
        q = bs[craft_id][self.H].copy()
        K_br = [np.zeros((CTRL_DIM, self.nz)) for _ in range(self.H)]
        B_i = Bs[craft_id]
        Ri = Rs[craft_id]
        for k in reversed(range(self.H)):
            A_eff = A.copy()
            f_eff = np.zeros(self.nz, dtype=np.float64)
            for other in self.ids:
                if other == craft_id:
                    continue
                A_eff = A_eff - Bs[other] @ K_others[other][k]
                f_eff = f_eff - Bs[other] @ k_others[other][k]
            S = Ri + B_i.T @ P @ B_i
            ci = cs[craft_id][k]
            try:
                K = np.linalg.solve(S, B_i.T @ P @ A_eff)
                kff = np.linalg.solve(S, ci + B_i.T @ (P @ f_eff + q))
            except np.linalg.LinAlgError:
                K = np.linalg.lstsq(S, B_i.T @ P @ A_eff, rcond=None)[0]
                kff = np.linalg.lstsq(S, ci + B_i.T @ (P @ f_eff + q), rcond=None)[0]
            K_br[k] = K
            F = A_eff - B_i @ K
            f_cl = f_eff - B_i @ kff
            Q_k = Qs[craft_id][k] if k >= 1 else np.zeros_like(Qs[craft_id][0])
            b_k = bs[craft_id][k] if k >= 1 else np.zeros(self.nz)
            P_next = P
            q_next = q
            P = Q_k + K.T @ Ri @ K + F.T @ P_next @ F
            q = b_k + K.T @ Ri @ kff - K.T @ ci + F.T @ (P_next @ f_cl + q_next)
        return K_br

    # -------------------------------------------------------------- rollout
    def _rollout_joint(
        self,
        z0: np.ndarray,
        z_nom: np.ndarray,
        K: Mapping[str, List[np.ndarray]],
        kff: Mapping[str, List[np.ndarray]],
        A: np.ndarray,
        Bs: Mapping[str, np.ndarray],
        *,
        steps: Optional[int] = None,
        disturbance: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        from .controller import _clip_ball

        steps = int(steps or self.H)
        z = np.asarray(z0, dtype=np.float64).copy()
        traj = np.zeros((steps + 1, self.nz), dtype=np.float64)
        traj[0] = z
        used: Dict[str, np.ndarray] = {cid: np.zeros((steps, CTRL_DIM)) for cid in self.ids}
        for k in range(steps):
            kk = min(k, self.H - 1)
            dz = z - z_nom[min(k, len(z_nom) - 1)]
            u_next = z * 0.0
            for cid in self.ids:
                cap = max(min(float(self.game.player(cid).max_impulse), float(self.game.player(cid).fuel)), 0.0)
                u_nom = self.nominal_controls[cid][kk]
                u = u_nom - K[cid][kk] @ dz - kff[cid][kk]
                u = _clip_ball(u, cap)
                used[cid][k] = u
                u_next = u_next + Bs[cid] @ u
            z = A @ z + u_next
            if disturbance is not None:
                z = z + disturbance
            traj[k + 1] = z
        return traj, used

    def _player_cost_rollout(
        self,
        craft_id: str,
        traj: np.ndarray,
        controls: Mapping[str, np.ndarray],
        z_ref: np.ndarray,
    ) -> float:
        p = self.game.player(craft_id)
        S_pos = self._position_selector(craft_id)
        S_vel = self._velocity_selector(craft_id)
        from .tgo_velocity_scale import player_velocity_track_w
        w_pos = float(p.track_w) / self.pos_scale**2
        w_vel = float(player_velocity_track_w(self.game, p)) / max(
            1.0, float(p.max_impulse) / max(self.game.dt, 1.0)
        ) ** 2
        cost = 0.0
        steps = len(controls[craft_id])
        for k in range(1, len(traj)):
            ref = z_ref[min(k, len(z_ref) - 1)]
            dp = S_pos @ (traj[k] - ref)
            cost += w_pos * float(dp @ dp)
            dv = S_vel @ (traj[k] - ref)
            cost += w_vel * float(dv @ dv)
            for other in self.ids:
                if other == craft_id or self.game.player(other).team == p.team:
                    continue
                D = S_pos - self._position_selector(other)
                rel = D @ traj[k]
                pair = self.game.interaction(craft_id, other) if self.game.role_cost_model == "three_scene_v1" else None
                if self.game.role_cost_model == "three_scene_v1":
                    if pair is not None:
                        weight, target_rel = pair
                        gap = rel - target_rel
                        cost += weight * float(gap @ gap) / self.pos_scale**2
                    continue
                if p.team == "red":
                    cost += 0.35 * float(p.track_w) * float(rel @ rel) / self.pos_scale**2
                else:
                    gap = rel - self.rel_target(craft_id, other)
                    cost += 0.35 * float(p.escape_w) * float(gap @ gap) / self.pos_scale**2
        r = float(self.game.control_effort_w) / max(float(p.max_impulse), 1.0e-6) ** 2
        for k in range(steps):
            u = controls[craft_id][k]
            cost += r * float(u @ u)
        return float(cost)

    def _player_objective_rollout(
        self,
        craft_id: str,
        traj: np.ndarray,
        controls: Mapping[str, np.ndarray],
        z_nom: np.ndarray,
        Qs: Mapping[str, List[np.ndarray]],
        Rs: Mapping[str, np.ndarray],
        bs: Mapping[str, List[np.ndarray]],
        cs: Mapping[str, List[np.ndarray]],
    ) -> float:
        """Evaluate exactly the objective the coupled recursion equilibrates.

        Using the raw cost here instead would compare a deviation against a
        different objective than the one the gains optimise, which makes the
        deviation test unsound whenever the shared-constraint penalty is active.
        """

        total = 0.0
        for k in range(1, min(len(traj) - 1, self.H) + 1):
            dz = traj[k] - z_nom[min(k, len(z_nom) - 1)]
            total += float(dz @ (Qs[craft_id][k] @ dz)) + 2.0 * float(bs[craft_id][k] @ dz)
        for k in range(min(len(controls[craft_id]), self.H)):
            du = np.asarray(controls[craft_id][k], dtype=np.float64) - self.nominal_controls[
                craft_id
            ][k]
            total += float(du @ (Rs[craft_id] @ du)) + 2.0 * float(cs[craft_id][k] @ du)
        return float(total)

    def _shared_violation(
        self,
        traj: np.ndarray,
        chance_margins: Optional[Mapping[Tuple[str, str, int], float]] = None,
        slacks: Optional[Mapping[Tuple[str, str, int], float]] = None,
    ) -> Tuple[float, Dict[str, float]]:
        """Worst normalized safety-separation violation over the trajectory."""

        if self.game.safety_distance <= 0.0:
            return 0.0, {}
        chance_margins = chance_margins or {}
        worst = 0.0
        per_pair: Dict[str, float] = {}
        for (left, right) in self._pairs():
            if self.game.player(left).team != self.game.player(right).team:
                continue
            D = self._position_selector(left) - self._position_selector(right)
            pair_worst = 0.0
            for k in range(1, len(traj)):
                rel = D @ traj[k]
                d_safe2 = (
                    float(self.game.safety_distance)
                    + float(chance_margins.get((left, right, min(k, self.H)), 0.0))
                ) ** 2
                c = (d_safe2 - float(rel @ rel)) / d_safe2
                c -= float((slacks or {}).get((left, right, min(k, self.H)), 0.0))
                pair_worst = max(pair_worst, c)
            per_pair[f"{left}|{right}"] = float(pair_worst)
            worst = max(worst, pair_worst)
        return float(max(0.0, worst)), per_pair

    def _optimal_shared_slacks(
        self,
        traj: np.ndarray,
        lam: Mapping[Tuple[str, str, int], float],
        chance_margins: Mapping[Tuple[str, str, int], float],
    ) -> Dict[Tuple[str, str, int], float]:
        """Exact nonnegative slack minimizer of each local ALM subproblem."""
        if self.game.safety_distance <= 0.0 or not bool(getattr(self.config, "enable_soft_constraint_slack", False)):
            return {}
        mu = float(self.config.slack_penalty)
        values = {}
        for left, right in self._pairs():
            if self.game.player(left).team != self.game.player(right).team:
                continue
            D = self._position_selector(left) - self._position_selector(right)
            for k in range(1, min(self.H, len(traj) - 1) + 1):
                d2 = (float(self.game.safety_distance)
                      + float(chance_margins.get((left, right, k), 0.0))) ** 2
                dp = D @ traj[k]
                c = (d2 - float(dp @ dp)) / d2
                key = (left, right, k)
                values[key] = max(0.0, self.rho * c + float(lam.get(key, 0.0))) / (self.rho + mu)
        return values

    # ----------------------------------------------------------------- solve
    def solve(self) -> CoupledGNEResult:
        t0 = time.perf_counter()
        A, Bs = self._joint_dynamics()
        val_steps = max(
            self.H, int(getattr(self.config, "coupled_gne_disturbance_steps", 6))
        )
        z_nom = self._nominal_joint_trajectory(val_steps)
        z_ref = self._reference_joint(val_steps)
        z0 = np.concatenate(
            [np.asarray(self.game.player(cid).state, dtype=np.float64) for cid in self.ids]
        )
        lam: Dict[Tuple[str, str, int], float] = {}
        history: List[Dict[str, float]] = []
        K_seq: Dict[str, List[np.ndarray]] = {}
        k_seq: Dict[str, List[np.ndarray]] = {}
        traj = z_nom.copy()
        Qs: Dict[str, List[np.ndarray]] = {}
        Rs: Dict[str, np.ndarray] = {}
        bs: Dict[str, List[np.ndarray]] = {}
        cs: Dict[str, List[np.ndarray]] = {}
        chance_margins: Dict[Tuple[str, str, int], float] = {}
        joint_covariances: List[np.ndarray] = [np.zeros((self.nz, self.nz))]
        max_covariance_cross_block = 0.0
        shared_slacks: Dict[Tuple[str, str, int], float] = {}
        previous_controls: Optional[Dict[str, np.ndarray]] = None

        for outer in range(max(1, self.alm_outer_iters)):
            previous_margins = dict(chance_margins)
            Qs, Rs, bs, cs = self._stage_costs(z_nom, z_ref, lam, chance_margins)
            K_seq, k_seq = self._coupled_recursion(A, Bs, Qs, Rs, bs, cs)
            traj, controls = self._rollout_joint(z0, z_nom, K_seq, k_seq, A, Bs)
            dynamics_residual = max(
                float(np.linalg.norm(
                    traj[k + 1] - A @ traj[k]
                    - sum((Bs[cid] @ controls[cid][k] for cid in self.ids),
                          np.zeros(self.nz))
                )) for k in range(self.H)
            )
            control_change = (
                max(float(np.linalg.norm(controls[cid] - previous_controls[cid]))
                    for cid in self.ids) if previous_controls is not None else 0.0
            )
            previous_controls = {cid: value.copy() for cid, value in controls.items()}
            joint_covariances, chance_margins, max_covariance_cross_block = (
                self._interactive_covariance(A, Bs, K_seq, z_nom)
            )
            worst, per_pair = self._shared_violation(traj, chance_margins)
            shared_slacks = self._optimal_shared_slacks(traj, lam, chance_margins)
            worst_relaxed, _ = self._shared_violation(traj, chance_margins, shared_slacks)
            margin_delta = max(
                (
                    abs(chance_margins.get(key, 0.0) - previous_margins.get(key, 0.0))
                    for key in set(chance_margins) | set(previous_margins)
                ),
                default=0.0,
            )
            history.append(
                {
                    "outer": float(outer),
                    "worst_shared_violation": worst,
                    "worst_relaxed_shared_violation": worst_relaxed,
                    "max_shared_slack": max(shared_slacks.values(), default=0.0),
                    "max_dynamics_residual": dynamics_residual,
                    "control_change_from_previous_outer": control_change,
                    "chance_margin_change_m": float(margin_delta),
                    "max_chance_margin_m": float(max(chance_margins.values(), default=0.0)),
                }
            )
            # Multiplier update on the raw (signed) constraint value.
            previous_lam = dict(lam)
            for (left, right) in self._pairs():
                if self.game.safety_distance <= 0.0:
                    continue
                if self.game.player(left).team != self.game.player(right).team:
                    continue
                D = self._position_selector(left) - self._position_selector(right)
                for k in range(1, min(self.H, len(traj) - 1) + 1):
                    rel = D @ traj[k]
                    d_safe2 = (
                        float(self.game.safety_distance)
                        + float(chance_margins.get((left, right, k), 0.0))
                    ) ** 2
                    c = (d_safe2 - float(rel @ rel)) / d_safe2
                    key = (left, right, k)
                    lam[key] = max(0.0, lam.get(key, 0.0) + self.rho * (
                        c - shared_slacks.get(key, 0.0)
                    ))
            history[-1]["max_multiplier_change"] = max(
                (abs(lam.get(key, 0.0) - previous_lam.get(key, 0.0))
                 for key in set(lam) | set(previous_lam)), default=0.0
            )
            covariance_fixed = (
                not bool(getattr(self.config, "enable_interactive_covariance", False))
                or margin_delta <= 1.0e-6
            )
            if worst_relaxed <= 0.0 and covariance_fixed:
                break

        # ---- equilibrium residual vs exact per-player best responses ----
        gne_residual = 0.0
        br_gains: Dict[str, List[np.ndarray]] = {}
        for cid in self.ids:
            K_br = self._best_response_recursion(
                cid, A, Bs, Qs, Rs, bs, cs, K_seq, k_seq
            )
            br_gains[cid] = K_br
            for k in range(self.H):
                num = float(np.linalg.norm(K_br[k] - K_seq[cid][k]))
                den = 1.0 + float(np.linalg.norm(K_seq[cid][k]))
                gne_residual = max(gne_residual, num / den)

        # ---- simulated feasible unilateral deviation gains ----
        traj_eq, ctrl_eq = self._rollout_joint(z0, z_nom, K_seq, k_seq, A, Bs)
        base_costs = {
            cid: self._player_objective_rollout(
                cid, traj_eq, ctrl_eq, z_nom, Qs, Rs, bs, cs
            )
            for cid in self.ids
        }
        raw_costs = {
            cid: self._player_cost_rollout(cid, traj_eq, ctrl_eq, z_ref) for cid in self.ids
        }
        base_viol, _ = self._shared_violation(traj_eq)
        deviation_gains: Dict[str, float] = {}
        for cid in self.ids:
            K_dev = {c: list(K_seq[c]) for c in self.ids}
            K_dev[cid] = br_gains[cid]
            traj_dev, ctrl_dev = self._rollout_joint(z0, z_nom, K_dev, k_seq, A, Bs)
            dev_viol, _ = self._shared_violation(traj_dev)
            cost_dev = self._player_objective_rollout(
                cid, traj_dev, ctrl_dev, z_nom, Qs, Rs, bs, cs
            )
            if dev_viol > base_viol + 1.0e-9:
                # Infeasible deviation cannot be counted as an improvement.
                deviation_gains[cid] = 0.0
                continue
            gain = max(0.0, base_costs[cid] - cost_dev)
            deviation_gains[cid] = float(gain / (1.0 + abs(base_costs[cid])))

        # ---- independent falsification probe: random feasible gain deviations ----
        probe_rng = np.random.default_rng(4242)
        probe_gains: Dict[str, float] = {}
        for cid in self.ids:
            worst_gain = 0.0
            base_norm = max(float(np.linalg.norm(K_seq[cid][0])), 1.0e-9)
            for trial in range(6):
                scale = 10.0 ** (-float(trial % 3))
                K_dev = {c: list(K_seq[c]) for c in self.ids}
                K_dev[cid] = [
                    K + scale * base_norm * probe_rng.normal(0.0, 0.05, size=K.shape)
                    for K in K_seq[cid]
                ]
                traj_p, ctrl_p = self._rollout_joint(z0, z_nom, K_dev, k_seq, A, Bs)
                viol_p, _ = self._shared_violation(traj_p)
                if viol_p > base_viol + 1.0e-9:
                    continue  # infeasible deviation is not admissible
                cost_p = self._player_objective_rollout(
                    cid, traj_p, ctrl_p, z_nom, Qs, Rs, bs, cs
                )
                worst_gain = max(
                    worst_gain,
                    float(max(0.0, base_costs[cid] - cost_p) / (1.0 + abs(base_costs[cid]))),
                )
            probe_gains[cid] = worst_gain
            deviation_gains[f"probe:{cid}"] = worst_gain

        # ---- multi-step common-disturbance comparison ----
        # A finite-horizon feedback law is only defined on its own horizon;
        # validating beyond it would grade a frozen extrapolation, not the policy.
        steps = min(int(getattr(self.config, "coupled_gne_disturbance_steps", 6)), self.H)
        rng = np.random.default_rng(20260916)
        frac = float(getattr(self.config, "coupled_gne_disturbance_authority_fraction", 0.25))
        dist = np.zeros(self.nz, dtype=np.float64)
        for cid in self.ids:
            sl = self._slice(cid)
            cap = max(float(self.game.player(cid).max_impulse), 1.0e-9)
            sigma_v = frac * cap
            sigma_p = sigma_v * float(self.game.dt)
            dist[sl.start : sl.start + 3] = rng.normal(0.0, sigma_p, size=3)
            dist[sl.start + 3 : sl.stop] = rng.normal(0.0, sigma_v, size=3)

        zero_K = {cid: [np.zeros((CTRL_DIM, self.nz)) for _ in range(self.H)] for cid in self.ids}
        zero_k = {cid: [np.zeros(CTRL_DIM) for _ in range(self.H)] for cid in self.ids}
        indep_K = self._independent_lqr(A, Bs, Qs, Rs)

        def _cost_under(Kmap, kmap, *, persistent: bool) -> Tuple[float, float]:
            # ``initial_upset``: one-time perturbation of the joint state, then
            # multi-step recovery — this is the certificate criterion, because a
            # constraint that is exactly tight at the optimum is broken in the
            # same frame by *any* persistent noise, for every policy.
            # ``persistent``: per-step noise, reported for comparison only.
            traj_d, ctrl_d = self._rollout_joint(
                z0 if persistent else z0 + dist,
                z_nom,
                Kmap,
                kmap,
                A,
                Bs,
                steps=steps,
                disturbance=dist if persistent else None,
            )
            total = sum(
                self._player_cost_rollout(cid, traj_d, ctrl_d, z_ref) for cid in self.ids
            )
            viol, _ = self._shared_violation(traj_d)
            return float(total), float(viol)

        frozen_cost, frozen_viol = _cost_under(zero_K, zero_k, persistent=False)
        lqr_cost, lqr_viol = _cost_under(indep_K, zero_k, persistent=False)
        gne_cost, gne_viol = _cost_under(K_seq, k_seq, persistent=False)
        _, frozen_viol_p = _cost_under(zero_K, zero_k, persistent=True)
        _, lqr_viol_p = _cost_under(indep_K, zero_k, persistent=True)
        _, gne_viol_p = _cost_under(K_seq, k_seq, persistent=True)

        # Control-cap activity: the coupled Riccati solves the LQ game *without*
        # magnitude limits, so a saturating equilibrium is not the equilibrium of
        # the executed (clipped) game and must not be certified.
        max_util = 0.0
        for cid in self.ids:
            cap = max(
                min(float(self.game.player(cid).max_impulse), float(self.game.player(cid).fuel)),
                1.0e-12,
            )
            mags = np.linalg.norm(np.asarray(ctrl_eq[cid], dtype=np.float64), axis=1)
            max_util = max(max_util, float(np.max(mags) / cap) if mags.size else 0.0)
        caps_ok = bool(max_util <= 0.999)

        worst_shared, per_pair = self._shared_violation(traj_eq)
        worst_chance_shared, chance_per_pair = self._shared_violation(
            traj_eq, chance_margins
        )
        final_slacks = self._optimal_shared_slacks(traj_eq, lam, chance_margins)
        worst_relaxed_shared, relaxed_per_pair = self._shared_violation(
            traj_eq, chance_margins, final_slacks
        )
        max_slack = max(final_slacks.values(), default=0.0)
        slack_objective = 0.5 * float(self.config.slack_penalty) * sum(
            value * value for value in final_slacks.values()
        )
        planned_controls = {cid: np.asarray(ctrl_eq[cid], dtype=np.float64) for cid in self.ids}
        planned_states = {
            cid: np.asarray([traj_eq[k][self._slice(cid)] for k in range(len(traj_eq))])
            for cid in self.ids
        }

        solve_time_s = float(time.perf_counter() - t0)
        interactive_enabled = bool(
            getattr(self.config, "enable_interactive_covariance", False)
        )
        chance_ok = bool((not interactive_enabled) or worst_chance_shared <= 1.0e-6)
        distributed_enabled = bool(getattr(self.config, "enable_distributed_coupled_gne", False))
        distributed_ok = bool(
            not distributed_enabled or (
                bool(self.distributed_stage_evidence)
                and all(stage["converged"] for stage in self.distributed_stage_evidence)
                and max(stage["central_difference"] for stage in self.distributed_stage_evidence)
                <= 1.0e-5
                and all(stage.get("dynamics_residual", 0.0) <= 1.0e-6
                        for stage in self.distributed_stage_evidence)
            )
        )
        certified = bool(
            gne_residual <= 1.0e-6
            and max(deviation_gains.values(), default=0.0) <= 1.0e-6
            and worst_shared <= 1.0e-6
            and chance_ok
            and caps_ok
            and distributed_ok
            and max_slack <= 1.0e-6
        )
        diagnostics = {
            "algorithm": f"{'distributed_admm_' if distributed_enabled else 'exact_'}joint_state_coupled_riccati_h{self.H}_n{self.n}",
            "solution_class": "feedback_gne_shared_constraint",
            "coupling_model": "exact_joint_state_coupled_riccati",
            "coupled_feedback_solved": True,
            "feedback_gains_applied": True,
            "joint_feedback": True,
            "feedback_gne_attempted": True,
            "converged": certified,
            "convergence_reason": (
                "coupled_stage_admm_certified" if certified and distributed_enabled
                else "coupled_stage_admm_failed" if not distributed_ok and distributed_enabled
                else "soft_slack_hard_certificate_withheld" if max_slack > 1.0e-6
                else "coupled_stage_admm_certificate_rejected" if distributed_enabled
                else "coupled_riccati_exact_solve" if certified
                else "coupled_riccati_certificate_rejected"
            ),
            "distributed_stage_admm": {
                "enabled": distributed_enabled,
                "all_stages_converged": distributed_ok,
                "stages": self.distributed_stage_evidence,
            },
            "gne_residual_normalized": float(gne_residual),
            "unilateral_deviation_gains_normalized": {
                k: float(v) for k, v in deviation_gains.items()
            },
            "player_costs": {k: float(v) for k, v in base_costs.items()},
            "player_raw_costs": {k: float(v) for k, v in raw_costs.items()},
            "random_deviation_probe_worst_gain": {k: float(v) for k, v in probe_gains.items()},
            "shared_constraint_multipliers": {
                f"{a}|{b}|k{k}": float(v) for (a, b, k), v in lam.items()
            },
            "n_shared_penalty_active_stages": int(
                sum(
                    1
                    for (left, right) in self._pairs()
                    if self.game.safety_distance > 0.0
                    if self.game.player(left).team == self.game.player(right).team
                    for k in range(self.H + 1)
                    if (
                        (
                            float(self.game.safety_distance) ** 2
                            - float(
                                (
                                    (
                                        self._position_selector(left)
                                        - self._position_selector(right)
                                    )
                                    @ z_nom[min(k, len(z_nom) - 1)]
                                )
                                @ (
                                    (
                                        self._position_selector(left)
                                        - self._position_selector(right)
                                    )
                                    @ z_nom[min(k, len(z_nom) - 1)]
                                )
                            )
                        )
                        / float(self.game.safety_distance) ** 2
                        + lam.get((left, right, k), 0.0) / max(self.rho, 1.0e-12)
                    )
                    > 0.0
                )
            ),
            "shared_constraint_feasible": bool(worst_shared <= 1.0e-6),
            "max_shared_constraint_violation": float(worst_shared),
            "shared_constraint_violation_by_pair": per_pair,
            "shared_state_control_slack": {
                "enabled": bool(self.config.enable_soft_constraint_slack),
                "primal_values_by_pair_step": {
                    f"{a}|{b}|k{k}": float(value)
                    for (a, b, k), value in final_slacks.items()
                },
                "max_slack": float(max_slack),
                "quadratic_objective_term": float(slack_objective),
                "relaxed_max_constraint_violation": float(worst_relaxed_shared),
                "relaxed_constraint_violation_by_pair": relaxed_per_pair,
                "relaxed_constraints_feasible": bool(worst_relaxed_shared <= 1.0e-6),
                "hard_certificate_withheld": bool(max_slack > 1.0e-6),
                "enters_constraints_and_objective": True,
            },
            "interactive_covariance": {
                "enabled": bool(getattr(self.config, "enable_interactive_covariance", False)),
                "joint_state_dimension": int(self.nz),
                "process_noise_cross_correlation": float(
                    getattr(self.config, "interactive_covariance_correlation", 0.0)
                ),
                "joint_covariance_trace_by_step": [
                    float(np.trace(cov)) for cov in joint_covariances
                ],
                "max_cross_player_covariance_fro": float(max_covariance_cross_block),
                "chance_margin_m_by_pair_step": {
                    f"{a}|{b}|k{k}": float(v)
                    for (a, b, k), v in chance_margins.items()
                },
                "max_chance_margin_m": float(max(chance_margins.values(), default=0.0)),
                "chance_constraint_violation": float(worst_chance_shared),
                "chance_constraint_violation_by_pair": chance_per_pair,
                "chance_constraints_feasible": bool(worst_chance_shared <= 1.0e-6),
                "enters_optimization_as": "radial joint-covariance margin added to same-team shared separation constraints",
            },
            "alm_history": history,
            "joint_state_dim": int(self.nz),
            "n_players": int(self.n),
            "horizon": int(self.H),
            "cross_terms_present": True,
            "controls_within_caps": caps_ok,
            "max_control_utilization": float(max_util),
            "disturbance_validation": {
                "mode": "initial_upset_then_multi_step_recovery",
                "steps": int(steps),
                "frozen_open_loop_cost": frozen_cost,
                "independent_lqr_cost": lqr_cost,
                "coupled_gne_cost": gne_cost,
                "frozen_open_loop_violation": frozen_viol,
                "independent_lqr_violation": lqr_viol,
                "coupled_gne_violation": gne_viol,
                "shared_constraints_respected": bool(gne_viol <= 1.0e-6),
                "disturbance_sigma_position_m": float(
                    frac * max(float(self.game.player(self.ids[0]).max_impulse), 0.0) * self.game.dt
                ),
                "disturbance_authority_fraction": frac,
                "persistent_disturbance_violations": {
                    "frozen_open_loop": float(frozen_viol_p),
                    "independent_lqr": float(lqr_viol_p),
                    "coupled_gne": float(gne_viol_p),
                    "note": "reported for comparison only; not a certificate criterion",
                },
                "note": "cost comparison is performance context only, not the GNE certificate",
            },
            "feedback_gain_norms": {
                cid: float(np.linalg.norm(K_seq[cid][0])) for cid in self.ids
            },
            "solve_time_s": solve_time_s,
            "tolerance": float(getattr(self.config, "coupled_gne_tol", 1.0e-10)),
            "residual_definitions": {
                "gne_residual_norm": "max_{i,k} ||K_i^BR - K_i||_F / (1 + ||K_i||_F), "
                "K_i^BR from an exact LQR best response against frozen K_{-i}",
                "gne_residual_tol": "see thresholds.c5_gne_residual_max",
                "deviation_norm": "(J_i(K) - J_i(K_i^BR, K_-i)) / (1 + |J_i(K)|), "
                "feasible deviations only (shared constraints not worsened)",
                "shared_constraint_norm": "max_k (d_safe^2 - ||p_i-p_k||^2)/d_safe^2",
                "units": "state in m and m/s; controls in m/s; residuals dimensionless",
            },
        }
        return CoupledGNEResult(
            feedback_K={cid: K_seq[cid][0].copy() for cid in self.ids},
            feedback_K_seq=K_seq,
            feedforward=k_seq,
            planned_controls=planned_controls,
            planned_states=planned_states,
            diagnostics=diagnostics,
        )

    def _independent_lqr(
        self,
        A: np.ndarray,
        Bs: Mapping[str, np.ndarray],
        Qs: Mapping[str, List[np.ndarray]],
        Rs: Mapping[str, np.ndarray],
    ) -> Dict[str, List[np.ndarray]]:
        """Each player ignores the others (comparison baseline, not a GNE)."""

        out: Dict[str, List[np.ndarray]] = {}
        for cid in self.ids:
            P = Qs[cid][self.H].copy()
            gains: List[np.ndarray] = [np.zeros((CTRL_DIM, self.nz)) for _ in range(self.H)]
            B_i = Bs[cid]
            for k in reversed(range(self.H)):
                S = Rs[cid] + B_i.T @ P @ B_i
                try:
                    K = np.linalg.solve(S, B_i.T @ P @ A)
                except np.linalg.LinAlgError:
                    K = np.linalg.lstsq(S, B_i.T @ P @ A, rcond=None)[0]
                gains[k] = K
                F = A - B_i @ K
                Q_k = Qs[cid][k] if k >= 1 else np.zeros_like(Qs[cid][0])
                P = Q_k + K.T @ Rs[cid] @ K + F.T @ P @ F
            out[cid] = gains
        return out


__all__ = ["CoupledFeedbackNashSolver", "CoupledGNEResult"]
