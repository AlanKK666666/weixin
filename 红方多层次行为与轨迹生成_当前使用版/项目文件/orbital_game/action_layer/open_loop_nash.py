"""C3 open-loop Nash / predicted-opponent OC solvers (NumPy ALM + Newton/LM).

Certificate-relevant conventions (pre-registered, see
``orbital_game/acceptance/thresholds.py``):

* Inequality constraints are written dimensionless as ``g(U) <= 0``.
* Augmented Lagrangian uses the standard shifted form
  ``L_i = J_i + (rho/2) * sum_k max(0, g_k + lam_k/rho)^2`` which is C1 and lets
  multipliers *decrease* on inactive constraints (``lam <- max(0, lam + rho*g)``
  with the **raw** ``g``, not the clamped violation).
* Stationarity (solve_cert_version ``constrained_qp_v1_20261013``) is measured on
  the joint map ``F(U) = col_i grad_{U_i} L_i`` with central differences (or the
  analytic separable QP gradient when applicable), projected onto the admissible
  pulse/fuel set ``Omega``, then scaled as
  ``stationarity_normalized = || u_cap * P_Omega[F] ||_inf / (1 + sum_i |L_i(U)-L_i(0)|)``.
  Free-response constant cost is excluded from the denominator so large tracking
  offsets cannot dilute the residual into a false accept.
* Unilateral best-response improvement is normalized per player:
  ``(J_i(U) - J_i(U_i^BR, U_-i)) / (1 + |J_i(U)|)`` and the candidate must not
  increase primal violation (feasible deviation only).
* Midterm red-only problems with zero safety/clearance coupling use the same
  constrained tracking QP as the independent auditor (pulse ball + fuel).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

from .game_problem import GameProblem, build_game_problem_from_action_input
from .types import ActionLayerConfig, ActionLayerInput


def _clip_ball(value: np.ndarray, radius: float) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(vector))
    if radius <= 0.0 or norm <= 1.0e-12:
        return np.zeros(3, dtype=np.float64) if radius <= 0.0 else vector.copy()
    return vector * (radius / norm) if norm > radius else vector.copy()


@dataclass
class OpenLoopNashResult:
    actions_dv: Dict[str, np.ndarray]
    planned_states: Dict[str, np.ndarray]
    planned_controls: Dict[str, np.ndarray]
    diagnostics: dict


class OpenLoopNashSolver:
    """Joint open-loop GNE: ``U = (U_red, U_blue)`` with cross-Jacobian LM steps.

    ``solution_class`` is ``open_loop_nash`` only when the pre-registered
    certificate passes: normalized stationarity, primal feasibility, dual
    feasibility, complementarity and every player's unilateral feasible
    best-response improvement.
    """

    def __init__(
        self,
        game: GameProblem,
        config: ActionLayerConfig | None = None,
        *,
        br_tol: float | None = None,
        fd_eps: float | None = None,
        stationarity_tol: float | None = None,
    ):
        self.game = game
        self.config = config or ActionLayerConfig()
        self.br_tol = float(
            br_tol
            if br_tol is not None
            else getattr(self.config, "open_loop_nash_br_tol", 5.0e-2)
        )
        # Central differences: 1e-6 keeps truncation ~1e-12 and roundoff ~1e-10.
        self.fd_eps = float(
            fd_eps
            if fd_eps is not None
            else getattr(self.config, "open_loop_nash_fd_eps", 1.0e-6)
        )
        # Outer step for differentiating F (must be >> fd_eps to stay accurate).
        self.jac_eps = float(getattr(self.config, "open_loop_jac_eps", 1.0e-3))
        self.stationarity_tol = float(
            stationarity_tol
            if stationarity_tol is not None
            else getattr(self.config, "open_loop_stationarity_tol", 1.0e-2)
        )
        self._hess_cond = 0.0
        self._kkt_history: list[float] = []
        self._line_search_alphas: list[float] = []
        self._alm_iters = 0
        self._newton_iters = 0
        self._lm_mu_history: list[float] = []

    # ------------------------------------------------------------------ scales
    def _control_cap(self, craft_id: str) -> float:
        p = self.game.player(craft_id)
        return max(min(float(p.max_impulse), float(p.fuel)), 1.0e-9)

    def _variable_scale(self) -> np.ndarray:
        """Per-variable control cap (m/s) used to make gradients dimensionless."""

        blocks = []
        for craft_id in self.game.ids:
            blocks.append(np.full(self.game.horizon * 3, self._control_cap(craft_id)))
        return np.concatenate(blocks) if blocks else np.zeros(0)

    # ------------------------------------------------------------------ costs
    def _player_cost(
        self,
        craft_id: str,
        sequences: Mapping[str, np.ndarray],
        predictions: Mapping[str, np.ndarray],
    ) -> float:
        game = self.game
        p = game.player(craft_id)
        pred = predictions[craft_id]
        ref = game.references.get(craft_id)
        pos_scale = max(500.0, 4.0 * float(game.safety_distance))
        vel_scale = max(1.0, float(p.max_impulse) / max(game.dt, 1.0))
        ctrl_scale = max(float(p.max_impulse), 1.0e-6)
        cost = 0.0

        for step in range(1, game.horizon + 1):
            if ref is not None and len(ref) > step:
                r = ref[min(step, len(ref) - 1)]
                cost += float(p.track_w) * float(
                    np.sum(((pred[step, :3] - r[:3]) / pos_scale) ** 2)
                )
                from .tgo_velocity_scale import player_velocity_track_w
                cost += float(player_velocity_track_w(game, p)) * float(
                    np.sum(((pred[step, 3:] - r[3:]) / vel_scale) ** 2)
                )

        for pulse in sequences[craft_id]:
            cost += float(game.control_effort_w) * float(np.sum((pulse / ctrl_scale) ** 2))

        # Cross-team: red closes on blue; blue escapes red. Smooth in U (no kinks).
        opponents = [q for q in game.players if q.team != p.team]
        for opp in opponents:
            opp_traj = predictions[opp.id]
            pair = game.interaction(craft_id, opp.id) if game.role_cost_model == "three_scene_v1" else None
            if game.role_cost_model == "three_scene_v1" and pair is None:
                continue
            for step in range(1, game.horizon + 1):
                if pair is not None:
                    weight, target_rel = pair
                    gap = pred[step, :3] - opp_traj[step, :3] - target_rel
                    cost += weight * float(gap @ gap) / pos_scale**2
                    continue
                d2 = float(np.sum((pred[step, :3] - opp_traj[step, :3]) ** 2))
                if p.team == "red":
                    cost += 0.35 * float(p.track_w) * d2 / pos_scale**2
                    if game.scenario_mode == "encircle" and game.ring_radius_m is not None:
                        ring = float(game.ring_radius_m)
                        # Smooth ring penalty on squared distance (no sqrt kink).
                        cost += 0.2 * ((d2 - ring**2) / pos_scale**2) ** 2
                else:
                    # Escape: reward separation smoothly, bounded near contact.
                    cost += float(p.escape_w) * pos_scale**2 / (d2 + pos_scale**2) * 0.05
                    if step == game.horizon:
                        cap2 = float(game.capture_radius) ** 2
                        # Smooth softplus-free quadratic on squared-distance deficit.
                        deficit = cap2 - d2
                        if deficit > 0.0:
                            cost += 2.0 * (deficit / max(cap2, 1.0)) ** 2

        # Same-team separation nudge (smooth, squared-distance based).
        teammates = [q for q in game.players if q.team == p.team and q.id != craft_id]
        d_safe2 = float(game.safety_distance) ** 2
        for mate in teammates:
            for step in range(1, game.horizon + 1):
                d2 = float(np.sum((pred[step, :3] - predictions[mate.id][step, :3]) ** 2))
                if d2 < d_safe2:
                    ratio = (d_safe2 - d2) / d_safe2
                    cost += 0.5 * ratio * ratio

        return float(cost)

    def _all_costs(
        self, sequences: Mapping[str, np.ndarray]
    ) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
        predictions = self.game.rollout_all(sequences)
        return (
            {cid: self._player_cost(cid, sequences, predictions) for cid in self.game.ids},
            predictions,
        )

    # ------------------------------------------------------------ constraints
    def _constraints_raw(self, sequences: Mapping[str, np.ndarray]) -> np.ndarray:
        """Dimensionless *shared* inequality constraints ``g(U) <= 0`` (NOT clamped).

        Per-player control-magnitude and fuel budgets are **not** listed here:
        they define the admissible set ``Omega`` and are enforced exactly by
        projection (:meth:`GameProblem.clip_sequences`).  Putting them in the
        ALM as well would double-count them and leave a permanent stationarity
        residual at the cap boundary.  Stationarity is therefore measured as the
        projected (natural) residual on ``Omega`` — see
        :meth:`_projected_gradient`.
        """

        game = self.game
        predictions = game.rollout_all(sequences)
        values: list[float] = []
        if game.max_range < 1.0e11:
            for p in game.players:
                for step in range(1, game.horizon + 1):
                    r2 = float(np.sum(predictions[p.id][step, :3] ** 2))
                    values.append(r2 / game.max_range**2 - 1.0)

        # Same-team safety separation (squared, smooth).
        d_safe2 = float(game.safety_distance) ** 2
        if d_safe2 > 0.0:
            for i, left in enumerate(game.players):
                for right in game.players[i + 1 :]:
                    if left.team != right.team:
                        continue
                    for step in range(1, game.horizon + 1):
                        d2 = float(np.sum((predictions[left.id][step, :3]
                                           - predictions[right.id][step, :3]) ** 2))
                        values.append((d_safe2 - d2) / d_safe2)

        # Cross-team keep-out before the terminal step (terminal allows capture).
        clear2 = max(float(game.opponent_clearance) * 0.25, 1.0) ** 2
        if game.opponent_clearance > 0.0:
            for left in game.players:
                for right in game.players:
                    if left.team == right.team or left.id >= right.id:
                        continue
                    for step in range(1, game.horizon):
                        d2 = float(np.sum((predictions[left.id][step, :3]
                                           - predictions[right.id][step, :3]) ** 2))
                        values.append((clear2 - d2) / clear2)
        return np.asarray(values, dtype=np.float64)

    def _constraints(self, sequences: Mapping[str, np.ndarray]) -> np.ndarray:
        """Violation part ``max(g, 0)`` (kept for legacy diagnostics)."""

        return np.maximum(self._constraints_raw(sequences), 0.0)

    # -------------------------------------------------------------- ALM terms
    def _alm_penalty(self, g: np.ndarray, lam: np.ndarray, rho: float) -> float:
        psi = np.maximum(0.0, g + lam / max(rho, 1.0e-12))
        return float(0.5 * rho * np.dot(psi, psi))

    def _lagrangian_player(
        self,
        craft_id: str,
        sequences: Mapping[str, np.ndarray],
        lam: np.ndarray,
        rho: float,
    ) -> float:
        predictions = self.game.rollout_all(sequences)
        g = self._constraints_raw(sequences)
        return self._player_cost(craft_id, sequences, predictions) + self._alm_penalty(
            g, lam, rho
        )

    def _lagrangian_all(
        self,
        sequences: Mapping[str, np.ndarray],
        lam: np.ndarray,
        rho: float,
    ) -> Dict[str, float]:
        """One rollout for every player's augmented Lagrangian (shared penalty)."""

        predictions = self.game.rollout_all(sequences)
        g = self._constraints_raw(sequences)
        pen = self._alm_penalty(g, lam, rho)
        return {
            cid: self._player_cost(cid, sequences, predictions) + pen
            for cid in self.game.ids
        }

    # ----------------------------------------------------------- derivatives
    def _stationarity(self, vector: np.ndarray, lam: np.ndarray, rho: float) -> np.ndarray:
        """``F(U) = col_i grad_{U_i} L_i`` via central differences."""

        flat = np.asarray(vector, dtype=np.float64).reshape(-1)
        gradient = np.zeros_like(flat)
        for craft_id in self.game.ids:
            sl = self.game.slice_player(craft_id)
            for index in range(sl.start, sl.stop):
                step = self.fd_eps * max(1.0, abs(flat[index]))
                plus = flat.copy()
                minus = flat.copy()
                plus[index] += step
                minus[index] -= step
                l_plus = self._lagrangian_player(
                    craft_id, self.game.unpack_controls(plus), lam, rho
                )
                l_minus = self._lagrangian_player(
                    craft_id, self.game.unpack_controls(minus), lam, rho
                )
                gradient[index] = (l_plus - l_minus) / (2.0 * step)
        return gradient

    def _full_jacobian(
        self, vector: np.ndarray, lam: np.ndarray, rho: float, residual: np.ndarray
    ) -> np.ndarray:
        """Cross Jacobian ``dF_i/dU_j`` by central differences on ``F``."""

        flat = np.asarray(vector, dtype=np.float64).reshape(-1)
        nvar = len(flat)
        jac = np.zeros((nvar, nvar), dtype=np.float64)
        for column in range(nvar):
            step = self.jac_eps * max(1.0, abs(flat[column]))
            plus = flat.copy()
            minus = flat.copy()
            plus[column] += step
            minus[column] -= step
            f_plus = self._stationarity(plus, lam, rho)
            f_minus = self._stationarity(minus, lam, rho)
            jac[:, column] = (f_plus - f_minus) / (2.0 * step)
        return jac

    def _projected_gradient(
        self, sequences: Mapping[str, np.ndarray], gradient: np.ndarray
    ) -> np.ndarray:
        """Remove gradient components blocked by the admissible set ``Omega``.

        ``Omega_i`` = {per-pulse ||u_k|| <= cap_i} ∩ {sum_k ||u_k|| <= fuel_i}.
        At an active boundary the outward part of the descent direction is
        infeasible, so KKT stationarity is the *projected* gradient, not the raw
        gradient.
        """

        flat = np.asarray(gradient, dtype=np.float64).reshape(-1).copy()
        for craft_id in self.game.ids:
            p = self.game.player(craft_id)
            cap = self._control_cap(craft_id)
            sl = self.game.slice_player(craft_id)
            block = flat[sl].reshape(self.game.horizon, 3)
            seq = np.asarray(sequences[craft_id], dtype=np.float64).reshape(self.game.horizon, 3)
            # Per-pulse ball constraints.
            for k in range(self.game.horizon):
                mag = float(np.linalg.norm(seq[k]))
                if mag >= cap * (1.0 - 1.0e-9) and mag > 1.0e-12:
                    normal = seq[k] / mag
                    along = float(np.dot(block[k], normal))
                    if along < 0.0:  # descent (-grad) points outward → blocked
                        block[k] = block[k] - along * normal
            # Aggregate fuel budget.
            fuel = max(float(p.fuel), 0.0)
            total = float(np.sum(np.linalg.norm(seq, axis=1)))
            if fuel > 0.0 and total >= fuel * (1.0 - 1.0e-9):
                normals = np.zeros_like(seq)
                for k in range(self.game.horizon):
                    mag = float(np.linalg.norm(seq[k]))
                    if mag > 1.0e-12:
                        normals[k] = seq[k] / mag
                nn = float(np.sum(normals * normals))
                if nn > 1.0e-12:
                    along = float(np.sum(block * normals))
                    if along < 0.0:
                        block = block - (along / nn) * normals
            flat[sl] = block.reshape(-1)
        return flat

    def _stationarity_normalized(
        self,
        vector: np.ndarray,
        lam: np.ndarray,
        rho: float,
    ) -> Tuple[float, np.ndarray]:
        """Dimensionless projected stationarity and the raw gradient.

        Denominator uses ``|L_i(U) - L_i(0)|`` so free-response constants in the
        tracking cost cannot mask a non-stationary control residual.
        """

        sequences = self.game.unpack_controls(vector)
        raw = self._stationarity(vector, lam, rho)
        proj = self._projected_gradient(sequences, raw)
        lag = self._lagrangian_all(sequences, lam, rho)
        zero = {cid: np.zeros((self.game.horizon, 3), dtype=np.float64) for cid in self.game.ids}
        lag0 = self._lagrangian_all(zero, lam, rho)
        denom = 1.0 + float(sum(abs(lag[cid] - lag0[cid]) for cid in self.game.ids))
        scale = self._variable_scale()
        value = float(np.max(np.abs(scale * proj)) / denom) if proj.size else 0.0
        return value, raw

    def verify_derivatives(
        self,
        vector: np.ndarray,
        lam: np.ndarray,
        rho: float,
        *,
        eps_list: Optional[List[float]] = None,
    ) -> Dict[str, object]:
        """Independent Richardson check of ``F`` against a coarser difference.

        This does not reuse the solver's own residual: it re-derives each
        player's gradient at several step sizes and reports agreement.
        """

        flat = np.asarray(vector, dtype=np.float64).reshape(-1)
        eps_list = eps_list or [1.0e-4, 1.0e-5, 1.0e-6]
        base = self._stationarity(flat, lam, rho)
        per_eps: Dict[str, float] = {}
        for eps in eps_list:
            grad = np.zeros_like(flat)
            for craft_id in self.game.ids:
                sl = self.game.slice_player(craft_id)
                for index in range(sl.start, sl.stop):
                    step = eps * max(1.0, abs(flat[index]))
                    plus = flat.copy()
                    minus = flat.copy()
                    plus[index] += step
                    minus[index] -= step
                    grad[index] = (
                        self._lagrangian_player(
                            craft_id, self.game.unpack_controls(plus), lam, rho
                        )
                        - self._lagrangian_player(
                            craft_id, self.game.unpack_controls(minus), lam, rho
                        )
                    ) / (2.0 * step)
            denom = max(float(np.max(np.abs(base))), 1.0e-12)
            per_eps[f"{eps:.0e}"] = float(np.max(np.abs(grad - base)) / denom)
        return {
            "relative_max_deviation_by_eps": per_eps,
            "max_relative_deviation": float(max(per_eps.values())) if per_eps else None,
            "reference_inf_norm": float(np.max(np.abs(base))) if base.size else 0.0,
            "method": "central_difference_richardson_independent_recompute",
        }

    # ------------------------------------------------------------------ seed
    def _seed(self) -> np.ndarray:
        sequences: Dict[str, np.ndarray] = {}
        for p in self.game.players:
            rule = self.game.rule_actions.get(p.id, np.zeros(3))
            seed = _clip_ball(rule, min(float(p.max_impulse), float(p.fuel)))
            if p.team == "blue" and float(np.linalg.norm(seed)) < 1.0e-12:
                reds = self.game.red_ids
                if reds:
                    delta = p.state[:3] - self.game.player(reds[0]).state[:3]
                    if float(np.linalg.norm(delta)) < 1.0e-9:
                        delta = np.array([1.0, 0.0, 0.0])
                    seed = 0.05 * delta / np.linalg.norm(delta) * min(p.max_impulse, 0.2)
            sequences[p.id] = np.tile(seed, (self.game.horizon, 1))
        return self.game.pack_controls(self.game.clip_sequences(sequences))

    # -------------------------------------------------------- best responses
    def _best_response_improvement(
        self,
        sequences: Mapping[str, np.ndarray],
        lam: np.ndarray,
        rho: float,
        *,
        steps: int = 30,
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Feasible unilateral BR search per player.

        Returns ``(raw_improvement, normalized_improvement)``.  A candidate is
        only accepted when it does not increase primal violation, so the
        reported improvement is a *feasible* deviation gain.
        """

        raw: Dict[str, float] = {}
        norm: Dict[str, float] = {}
        base_costs, _ = self._all_costs(sequences)
        base_violation = float(np.max(np.maximum(self._constraints_raw(sequences), 0.0), initial=0.0))
        penalty = 1.0e3

        def _objective(seq: Mapping[str, np.ndarray], cid: str) -> Tuple[float, float]:
            costs, _pred = self._all_costs(seq)
            g = self._constraints_raw(seq)
            viol = float(np.max(np.maximum(g, 0.0), initial=0.0))
            return costs[cid], viol

        for craft_id in self.game.ids:
            cap = self._control_cap(craft_id)
            base_cost = base_costs[craft_id]
            best_seq = {k: np.asarray(v, dtype=np.float64).copy() for k, v in sequences.items()}
            best_cost = base_cost
            u_i = best_seq[craft_id].reshape(-1).copy()
            alpha = 0.25 * cap

            def _merit(u_flat: np.ndarray) -> float:
                trial = dict(best_seq)
                trial[craft_id] = u_flat.reshape(self.game.horizon, 3)
                trial = self.game.clip_sequences(trial)
                cost, viol = _objective(trial, craft_id)
                return cost + penalty * max(0.0, viol - base_violation) ** 2

            for _ in range(steps):
                # Central-difference gradient of the merit in own block only.
                grad = np.zeros_like(u_i)
                for index in range(len(u_i)):
                    step = self.fd_eps * max(1.0, abs(u_i[index]))
                    plus = u_i.copy()
                    minus = u_i.copy()
                    plus[index] += step
                    minus[index] -= step
                    grad[index] = (_merit(plus) - _merit(minus)) / (2.0 * step)
                gnorm = float(np.linalg.norm(grad))
                if gnorm <= 1.0e-14:
                    break
                direction = -grad / gnorm
                improved = False
                trial_alpha = alpha
                for _ls in range(12):
                    candidate = u_i + trial_alpha * direction
                    trial = dict(best_seq)
                    trial[craft_id] = candidate.reshape(self.game.horizon, 3)
                    trial = self.game.clip_sequences(trial)
                    cost, viol = _objective(trial, craft_id)
                    if cost < best_cost - 1.0e-14 and viol <= base_violation + 1.0e-9:
                        best_cost = cost
                        best_seq = trial
                        u_i = np.asarray(trial[craft_id], dtype=np.float64).reshape(-1)
                        alpha = min(trial_alpha * 1.5, cap)
                        improved = True
                        break
                    trial_alpha *= 0.5
                if not improved:
                    alpha *= 0.35
                    if alpha < 1.0e-9 * max(cap, 1.0):
                        break
            gain = float(max(0.0, base_cost - best_cost))
            raw[craft_id] = gain
            norm[craft_id] = float(gain / (1.0 + abs(base_cost)))
        return raw, norm

    def _slsqp_best_response_polish(
        self,
        sequences: Mapping[str, np.ndarray],
        *,
        sweeps: int = 2,
    ) -> Tuple[Dict[str, np.ndarray], List[dict]]:
        """Polish a joint candidate with constrained unilateral responses.

        Newton/LM solves the joint first-order map efficiently, but a projected
        boundary solution can stall before an individual player's constrained
        optimum is reached.  This final Gauss--Seidel sweep solves each finite
        horizon player's actual problem while fixing the other players.  It is
        only a polishing step: a response is accepted when it lowers that
        player's original cost and does not increase the shared violation.
        The independent post-solve stationarity and deviation checks remain the
        authority for certification.
        """

        from scipy.optimize import minimize

        current = {
            cid: np.asarray(value, dtype=np.float64).copy()
            for cid, value in sequences.items()
        }
        history: List[dict] = []
        for sweep in range(max(0, int(sweeps))):
            sweep_gain = 0.0
            for craft_id in self.game.ids:
                player = self.game.player(craft_id)
                cap = self._control_cap(craft_id)
                base_cost = self._all_costs(current)[0][craft_id]
                base_violation = float(
                    np.max(np.maximum(self._constraints_raw(current), 0.0), initial=0.0)
                )
                x0 = np.asarray(current[craft_id], dtype=np.float64).reshape(-1)

                def _trial(x: np.ndarray) -> Dict[str, np.ndarray]:
                    candidate = {k: np.asarray(v).copy() for k, v in current.items()}
                    candidate[craft_id] = np.asarray(x, dtype=np.float64).reshape(
                        self.game.horizon, 3
                    )
                    return candidate

                def _objective(x: np.ndarray) -> float:
                    candidate = _trial(x)
                    predictions = self.game.rollout_all(candidate)
                    return self._player_cost(craft_id, candidate, predictions)

                constraints = []
                for step in range(self.game.horizon):
                    constraints.append(
                        {
                            "type": "ineq",
                            "fun": lambda x, step=step: cap
                            - float(
                                np.linalg.norm(
                                    np.asarray(x).reshape(self.game.horizon, 3)[step]
                                )
                            ),
                        }
                    )
                constraints.append(
                    {
                        "type": "ineq",
                        "fun": lambda x: float(player.fuel)
                        - float(
                            np.sum(
                                np.linalg.norm(
                                    np.asarray(x).reshape(self.game.horizon, 3), axis=1
                                )
                            )
                        ),
                    }
                )
                # Shared inequalities use the solver convention g(U) <= 0.
                constraints.append(
                    {
                        "type": "ineq",
                        "fun": lambda x: -self._constraints_raw(_trial(x)),
                    }
                )
                result = minimize(
                    _objective,
                    x0,
                    method="SLSQP",
                    bounds=[(-cap, cap)] * len(x0),
                    constraints=constraints,
                    options={"ftol": 1.0e-12, "maxiter": 300, "disp": False},
                )
                candidate = _trial(result.x)
                candidate_cost = _objective(result.x)
                candidate_violation = float(
                    np.max(
                        np.maximum(self._constraints_raw(candidate), 0.0), initial=0.0
                    )
                )
                accepted = bool(
                    np.all(np.isfinite(result.x))
                    and candidate_cost < base_cost - 1.0e-14
                    and candidate_violation <= base_violation + 1.0e-9
                )
                gain = 0.0
                if accepted:
                    current = candidate
                    gain = float((base_cost - candidate_cost) / (1.0 + abs(base_cost)))
                    sweep_gain = max(sweep_gain, gain)
                history.append(
                    {
                        "sweep": sweep + 1,
                        "player": craft_id,
                        "accepted": accepted,
                        "optimizer_success": bool(result.success),
                        "optimizer_status": int(result.status),
                        "normalized_gain": gain,
                        "shared_violation": candidate_violation,
                    }
                )
            if sweep_gain <= 1.0e-12:
                break
        return current, history

    def _separable_red_tracking_oc(self) -> bool:
        """True when each red player's midterm cost depends only on own controls."""
        game = self.game
        if game.blue_ids:
            return False
        if float(game.safety_distance) > 0.0:
            return False
        return True

    def _solve_separable_constrained_qp(self) -> Tuple[bool, Dict[str, np.ndarray]]:
        """Primary constrained QP (own rollout quadratic + FISTA + Newton polish).

        Does not call the independent auditor implementation.
        """
        from .separable_qp_primary import solve_primary_separable

        ok, controls, info = solve_primary_separable(self)
        self._separable_qp_info = info
        if not ok:
            seed = self.game.unpack_controls(self._seed())
            return False, self.game.clip_sequences(seed)
        return True, controls

    # ----------------------------------------------------------------- solve
    def solve(self) -> OpenLoopNashResult:
        cfg = self.config
        game = self.game
        t_start = time.perf_counter()
        vector = self._seed()
        g0 = self._constraints_raw(game.unpack_controls(vector))
        lam = np.zeros_like(g0)
        rho = float(cfg.open_loop_rho_init)
        scale = self._variable_scale()
        reason = "max_iters"
        stat_norm = float("inf")
        final_kkt = float("inf")
        used_separable_qp = False

        if self._separable_red_tracking_oc():
            qp_ok, sequences_qp = self._solve_separable_constrained_qp()
            if qp_ok:
                vector = game.pack_controls(sequences_qp)
                used_separable_qp = True
                reason = "separable_constrained_qp"
                stat_norm, _ = self._stationarity_normalized(vector, lam, rho)

        outer_iters = max(1, int(cfg.open_loop_alm_outer_iters))
        inner_iters = max(1, int(cfg.open_loop_newton_iters))
        mu = 1.0e-6

        for outer in range(outer_iters):
            if used_separable_qp and reason == "separable_constrained_qp":
                # Confirm shared inequalities; otherwise refine with ALM.
                self._alm_iters = outer + 1
                sequences = game.unpack_controls(vector)
                g = self._constraints_raw(sequences)
                lam = np.maximum(0.0, lam + rho * g)
                rho = min(float(cfg.open_loop_rho_max), rho * float(cfg.open_loop_rho_scale))
                stat_norm, residual = self._stationarity_normalized(vector, lam, rho)
                final_kkt = float(np.linalg.norm(residual))
                self._kkt_history.append(stat_norm)
                if float(np.max(np.maximum(g, 0.0), initial=0.0)) <= 0.0:
                    break
                used_separable_qp = False
                reason = "separable_qp_shared_constraint_refine"
            self._alm_iters = outer + 1
            for _inner in range(inner_iters):
                self._newton_iters += 1
                stat_norm, residual = self._stationarity_normalized(vector, lam, rho)
                final_kkt = float(np.linalg.norm(residual))
                self._kkt_history.append(stat_norm)
                if stat_norm <= self.stationarity_tol:
                    reason = "stationarity_tol"
                    break

                jac = self._full_jacobian(vector, lam, rho, residual)
                try:
                    singular = np.linalg.svd(jac, compute_uv=False)
                    self._hess_cond = float(singular[0] / max(singular[-1], 1.0e-16))
                except np.linalg.LinAlgError:
                    self._hess_cond = float("inf")

                # Levenberg-Marquardt on ||F||^2: robust when J is ill-conditioned.
                accepted = False
                for _lm in range(8):
                    lhs = jac.T @ jac + mu * np.eye(len(vector))
                    rhs = -jac.T @ residual
                    try:
                        delta = np.linalg.solve(lhs, rhs)
                    except np.linalg.LinAlgError:
                        delta = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
                    if not np.all(np.isfinite(delta)):
                        mu *= 10.0
                        continue
                    max_step = 2.0 * float(np.max(scale)) * np.sqrt(max(game.horizon, 1))
                    step_norm = float(np.linalg.norm(delta))
                    if step_norm > max_step:
                        delta *= max_step / step_norm
                    alpha = 1.0
                    for _ls in range(int(getattr(cfg, "line_search_max_iters", 8))):
                        trial = game.pack_controls(
                            game.clip_sequences(game.unpack_controls(vector + alpha * delta))
                        )
                        trial_stat, _trial_raw = self._stationarity_normalized(trial, lam, rho)
                        if trial_stat < stat_norm:
                            vector = trial
                            self._line_search_alphas.append(alpha)
                            mu = max(mu * 0.4, 1.0e-12)
                            accepted = True
                            break
                        alpha *= 0.5
                    if accepted:
                        break
                    mu *= 10.0
                self._lm_mu_history.append(float(mu))
                if not accepted:
                    reason = "lm_stalled"
                    break
            sequences = game.unpack_controls(vector)
            g = self._constraints_raw(sequences)
            # Multiplier update on the RAW constraint: inactive constraints relax.
            lam = np.maximum(0.0, lam + rho * g)
            rho = min(float(cfg.open_loop_rho_max), rho * float(cfg.open_loop_rho_scale))
            if reason in {"stationarity_tol"} and float(np.max(np.maximum(g, 0.0), initial=0.0)) <= 0.0:
                break

        sequences = game.clip_sequences(game.unpack_controls(vector))
        polish_history: List[dict] = []
        # Boundary / shared-constraint polish for both joint Nash and red-only OC.
        # (Previously red-only business skipped polish and could stop early.)
        pre_br_raw, pre_br_norm = self._best_response_improvement(sequences, lam, rho)
        pre_worst_br = float(max(pre_br_norm.values())) if pre_br_norm else 0.0
        if pre_worst_br > self.br_tol:
            polished, polish_history = self._slsqp_best_response_polish(
                sequences,
                sweeps=int(getattr(cfg, "open_loop_br_polish_sweeps", 2)),
            )
            old_vector = game.pack_controls(sequences)
            new_vector = game.pack_controls(polished)
            old_stat, _ = self._stationarity_normalized(old_vector, lam, rho)
            new_stat, _ = self._stationarity_normalized(new_vector, lam, rho)
            old_violation = float(
                np.max(np.maximum(self._constraints_raw(sequences), 0.0), initial=0.0)
            )
            new_violation = float(
                np.max(np.maximum(self._constraints_raw(polished), 0.0), initial=0.0)
            )
            if new_violation <= old_violation + 1.0e-9 and new_stat <= old_stat:
                sequences = polished
                reason = "best_response_polished"
        vector = game.pack_controls(sequences)
        predictions = game.rollout_all(sequences)
        costs = {cid: self._player_cost(cid, sequences, predictions) for cid in game.ids}

        # ---- final residual decomposition (all dimensionless) ----
        stat_norm, residual = self._stationarity_normalized(vector, lam, rho)
        final_kkt = float(np.linalg.norm(residual))
        lag = self._lagrangian_all(sequences, lam, rho)
        g = self._constraints_raw(sequences)
        primal_violation = float(np.max(np.maximum(g, 0.0), initial=0.0))
        dual_violation = float(np.max(np.maximum(-lam, 0.0), initial=0.0))
        complementarity = (
            float(np.max(np.minimum(np.maximum(-g, 0.0), lam), initial=0.0)) if g.size else 0.0
        )
        # Standard KKT complementarity is lambda_k * g_k = 0.  Keep the
        # historical min(slack, lambda) diagnostic for compatibility, but do
        # not let it certify a point on its own: it can understate the defect
        # when both factors are small but their product is still above the
        # declared tolerance after scaling.
        complementarity_product = (
            float(np.max(np.abs(lam * g), initial=0.0)) if g.size else 0.0
        )
        br_raw, br_norm = self._best_response_improvement(sequences, lam, rho)
        worst_br = float(max(br_norm.values())) if br_norm else 0.0

        feasible = primal_violation <= 1.0e-6
        stat_pass = stat_norm <= self.stationarity_tol
        br_pass = worst_br <= self.br_tol
        dual_pass = (
            dual_violation <= 0.0
            and complementarity <= 1.0e-6
            and complementarity_product <= 1.0e-6
        )
        certified = bool(stat_pass and br_pass and feasible and dual_pass and game.blue_ids)

        if certified:
            solution_class = "open_loop_nash"
            reason = "joint_nash_certificate"
        elif game.blue_ids:
            solution_class = "joint_open_loop_candidate_not_certified"
        else:
            solution_class = "optimal_control_against_predicted_opponent"
            if reason not in {"separable_constrained_qp", "separable_qp_shared_constraint_refine",
                              "best_response_polished", "stationarity_tol"}:
                reason = "no_blue_decision_vars"

        solve_time_s = float(time.perf_counter() - t_start)
        actions = {cid: sequences[cid][0].copy() for cid in game.ids}
        diagnostics = {
            "algorithm": f"open_loop_nash_alm_lm_h{game.horizon}",
            "solution_class": solution_class,
            "converged": bool(certified),
            "convergence_reason": reason,
            "tolerance": self.stationarity_tol,
            # legacy / aggregate residual fields
            "kkt_residual": stat_norm,
            "kkt_residual_raw_inf_norm": float(np.max(np.abs(residual)), ) if residual.size else 0.0,
            "kkt_residual_raw_l2": final_kkt,
            "kkt_residual_history": list(self._kkt_history),
            "max_constraint_violation": primal_violation,
            "hessian_condition": float(self._hess_cond),
            "hessian_condition_number": float(self._hess_cond),
            "line_search_alphas": list(self._line_search_alphas),
            "lm_mu_history": list(self._lm_mu_history),
            "best_response_improvement": dict(br_raw),
            "best_response_residuals": dict(br_norm),
            "best_response_residual": worst_br,
            "pre_polish_best_response_improvement": dict(pre_br_raw),
            "pre_polish_best_response_residuals": dict(pre_br_norm),
            "best_response_polish_history": polish_history,
            "alm_iterations": self._alm_iters,
            "newton_iterations": self._newton_iters,
            "iteration_count": int(self._alm_iters + self._newton_iters),
            "joint_feedback": False,
            "normalized_primal": None,
            "normalized_dual": None,
            "horizon": game.horizon,
            "dynamics_model": game.dynamics_backend,
            "optimization_dynamics": str(game.optimization_dynamics or game.dynamics_backend),
            "n_agents": len(game.ids),
            "has_blue_decision_vars": bool(game.blue_ids),
            "constraints_feasible": bool(feasible),
            # ---- C3 certificate evidence ----
            "players": [
                {
                    "id": p.id,
                    "team": p.team,
                    "role": p.role,
                    "n_controls": int(game.horizon * 3),
                    "max_impulse_mps": float(p.max_impulse),
                }
                for p in game.players
            ],
            "control_variables": int(len(vector)),
            "player_costs": {cid: float(costs[cid]) for cid in game.ids},
            "player_augmented_costs": {cid: float(lag[cid]) for cid in game.ids},
            "joint_solve_executed": True,
            "stationarity_residual_normalized": stat_norm,
            "best_response_improvements_normalized": dict(br_norm),
            "primal_violation": primal_violation,
            "dual_feasibility_violation": dual_violation,
            "complementarity_residual": complementarity,
            "complementarity_product_residual": complementarity_product,
            "n_constraints": int(g.size),
            "n_active_constraints": int(np.sum(g > -1.0e-8)),
            "multiplier_inf_norm": float(np.max(np.abs(lam), initial=0.0)),
            "alm_rho_final": float(rho),
            "solve_time_s": solve_time_s,
            "solve_cert_version": "constrained_qp_v1_20261013",
            "used_separable_constrained_qp": bool(used_separable_qp or reason == "separable_constrained_qp"),
            "separable_qp_info": getattr(self, "_separable_qp_info", None),
            "residual_definitions": {
                "stationarity_norm": (
                    "max_j |u_cap_j * P_Omega[dL_i/dU_j]| / (1 + sum_i |L_i(U)-L_i(0)|) "
                    "(projected/natural residual; constant free-response cost excluded)"
                ),
                "stationarity_tol": self.stationarity_tol,
                "br_norm": "(J_i(U) - J_i(U_i^BR, U_-i)) / (1 + |J_i(U)|), feasible deviation only",
                "br_tol": self.br_tol,
                "primal_norm": "max_k max(0, g_k) with g dimensionless (ratio form)",
                "dual_norm": "max_k max(0, -lambda_k)",
                "complementarity_norm": "max_k min(max(0,-g_k), lambda_k)",
                "complementarity_product_norm": "max_k |lambda_k * g_k|",
                "units": "controls in m/s (delta-v); constraints and residuals dimensionless",
                "derivative_method": "central differences, eps=%g (grad) / %g (Jacobian)"
                % (self.fd_eps, self.jac_eps),
            },
        }
        return OpenLoopNashResult(
            actions_dv=actions,
            planned_states=predictions,
            planned_controls=sequences,
            diagnostics=diagnostics,
        )


def solve_predicted_opponent_oc(
    problem: ActionLayerInput,
    config: ActionLayerConfig,
    ids: list[str],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], dict]:
    """Delivery-default red-only open-loop OC against exogenous opponent tracks."""

    from orbital_game.action_layer.controller import _OpenLoopALMNewton

    solver=_OpenLoopALMNewton(problem, config, ids)
    if config.open_loop_offline_optimality:
        from .offline_oc import solve_offline_oc
        actions, states, controls, diagnostics = solve_offline_oc(solver)
    else:
        actions, states, controls, diagnostics = solver.solve()
    diagnostics = dict(diagnostics)
    diagnostics.setdefault("solution_class", "optimal_control_against_predicted_opponent")
    diagnostics.setdefault("joint_feedback", False)
    diagnostics.setdefault("best_response_residuals", {})
    diagnostics.setdefault("iteration_count", int(
        diagnostics.get("alm_iterations", 0) + diagnostics.get("newton_iterations", 0)
    ))
    diagnostics.setdefault("converged", float(diagnostics.get("kkt_residual", 1.0)) <= float(config.open_loop_newton_tol) * 50.0)
    diagnostics.setdefault("tolerance", float(config.open_loop_newton_tol))
    diagnostics.setdefault("normalized_primal", None)
    diagnostics.setdefault("normalized_dual", None)
    diagnostics.setdefault("has_blue_decision_vars", False)
    diagnostics.setdefault("joint_solve_executed", False)
    return actions, states, controls, diagnostics


def solve_open_loop_nash_from_action_input(
    problem: ActionLayerInput,
    config: ActionLayerConfig,
    *,
    nash_validation_mode: bool = False,
    blue_players=None,
) -> OpenLoopNashResult:
    game = build_game_problem_from_action_input(
        problem,
        config,
        blue_players=blue_players,
        nash_validation_mode=nash_validation_mode
        or bool(getattr(problem, "nash_validation_mode", False))
        or bool(getattr(problem, "blue_players", {})),
    )
    extra_blue = getattr(problem, "blue_players", None)
    if extra_blue and blue_players is None:
        game = build_game_problem_from_action_input(
            problem,
            config,
            blue_players=extra_blue,
            nash_validation_mode=True,
        )
    return OpenLoopNashSolver(
        game,
        config,
        br_tol=float(getattr(config, "open_loop_nash_br_tol", 5.0e-2)),
    ).solve()


__all__ = [
    "OpenLoopNashResult",
    "OpenLoopNashSolver",
    "solve_predicted_opponent_oc",
    "solve_open_loop_nash_from_action_input",
]
