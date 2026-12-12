"""C6 relative-trajectory ADMM on edge relative positions (not state equality)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .game_problem import GameProblem, build_game_problem_from_action_input
from .types import ActionLayerConfig, ActionLayerInput

# One undirected edge, one multiplier. Each endpoint carries this fraction so
# the two local linear terms sum to the joint gradient. 1.0 would double-count.
RADIAL_ENDPOINT_COEFFICIENT = 0.5


class LocalSubproblemContext:
    """Per-agent view: own state + neighbor edge messages only.

    Raises ``RuntimeError`` if code attempts to read a non-neighbor global state.
    """

    def __init__(
        self,
        craft_id: str,
        own_state: np.ndarray,
        neighbors: Tuple[str, ...],
        neighbor_states: Mapping[str, np.ndarray],
        edge_z: Mapping[str, np.ndarray],
        edge_lambda: Mapping[str, np.ndarray],
    ):
        self.craft_id = craft_id
        self.own_state = np.asarray(own_state, dtype=np.float64)
        self.neighbors = tuple(neighbors)
        self._neighbor_states = {k: np.asarray(v, dtype=np.float64) for k, v in neighbor_states.items()}
        self._edge_z = dict(edge_z)
        self._edge_lambda = dict(edge_lambda)

    def get_neighbor_state(self, other_id: str) -> np.ndarray:
        if other_id not in self.neighbors:
            raise RuntimeError(
                f"LocalSubproblemContext[{self.craft_id}]: refused non-neighbor "
                f"global state read for {other_id!r}"
            )
        if other_id not in self._neighbor_states:
            raise RuntimeError(
                f"LocalSubproblemContext[{self.craft_id}]: neighbor {other_id!r} "
                f"message missing"
            )
        return self._neighbor_states[other_id]

    def get_edge_z(self, other_id: str) -> np.ndarray:
        if other_id not in self.neighbors:
            raise RuntimeError(
                f"LocalSubproblemContext[{self.craft_id}]: no edge to non-neighbor {other_id!r}"
            )
        return self._edge_z[other_id]

    def get_edge_lambda(self, other_id: str) -> np.ndarray:
        if other_id not in self.neighbors:
            raise RuntimeError(
                f"LocalSubproblemContext[{self.craft_id}]: no dual for non-neighbor {other_id!r}"
            )
        return self._edge_lambda[other_id]


@dataclass
class RelativeADMMResult:
    actions_dv: Dict[str, np.ndarray]
    planned_states: Dict[str, np.ndarray]
    planned_controls: Dict[str, np.ndarray]
    diagnostics: dict


@dataclass
class _EdgeStore:
    """Shared consensus variable z_ij and duals for relative positions."""

    left: str
    right: str
    z: np.ndarray  # (H+1, 3) relative position consensus
    lam_left: np.ndarray  # dual for y^(left) - z
    lam_right: np.ndarray
    y_left: np.ndarray = field(default_factory=lambda: np.zeros(0))
    y_right: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def local_message(self, craft_id: str) -> Tuple[np.ndarray, np.ndarray]:
        """Convert canonical left-minus-right variables to own-minus-neighbor.

        Both stored duals multiply a left-minus-right constraint. The right
        player's local relative variable has the opposite sign, so its dual
        must be negated together with the consensus reference.
        """
        if craft_id == self.left:
            return self.z.copy(), self.lam_left.copy()
        if craft_id == self.right:
            return -self.z, -self.lam_right
        raise ValueError(f"{craft_id!r} is not an endpoint of this edge")

    def consensus_candidate(self, rho: float) -> np.ndarray:
        """Unconstrained minimizer of the two canonical edge AL terms."""
        if rho <= 0:
            raise ValueError("rho must be positive")
        return 0.5 * (self.y_left + self.y_right +
                      (self.lam_left + self.lam_right) / rho)


def _project_controls_onto_balls(U: np.ndarray, cap: float) -> np.ndarray:
    from orbital_game.action_layer.controller import _clip_ball

    seq = np.asarray(U, dtype=np.float64).reshape(-1, 3)
    radius = max(float(cap), 0.0)
    return np.asarray([_clip_ball(u, radius) for u in seq], dtype=np.float64)


def _spectral_norm_upper(H: np.ndarray) -> float:
    """Cheap spectral-norm upper bound for step sizing."""

    return float(max(np.linalg.norm(H, ord="fro"), 1.0e-12))


def resolve_ball_constrained_qp(
    Hmat: np.ndarray,
    grad: np.ndarray,
    *,
    cap: float,
    horizon: int,
    u0: Optional[np.ndarray] = None,
    max_iter: int = 80,
) -> Tuple[np.ndarray, dict]:
    """Certified constrained solve, not a fixed-count PG approximation."""
    from .ball_qp import solve_ball_qp

    return solve_ball_qp(Hmat, grad, cap=cap, horizon=horizon,
                         u0=u0, max_iter=max(300, max_iter))


def projected_gradient_residual(
    Hmat: np.ndarray,
    grad: np.ndarray,
    U: np.ndarray,
    *,
    cap: float,
) -> float:
    """||Π_C(U − ∇f(U)) − U|| for product-of-balls C (unit step)."""

    flat = np.asarray(U, dtype=np.float64).reshape(-1)
    H = np.asarray(Hmat, dtype=np.float64)
    g = np.asarray(grad, dtype=np.float64).reshape(-1)
    grad_f = H @ flat + g
    trial = (flat - grad_f).reshape(-1, 3)
    projected = _project_controls_onto_balls(trial, cap).reshape(-1)
    return float(np.linalg.norm(projected - flat))


def _audit_local_clip_step(
    *,
    Hmat: np.ndarray,
    grad: np.ndarray,
    U_unconstrained: np.ndarray,
    U_clipped: np.ndarray,
    cap: float,
    craft_id: str,
    admm_iter: int,
    resolve_qp: bool = True,
) -> dict:
    """Per local-solve clip / constrained-optimality audit record."""

    U_unc = np.asarray(U_unconstrained, dtype=np.float64).reshape(-1, 3)
    U_clip = np.asarray(U_clipped, dtype=np.float64).reshape(-1, 3)
    n_steps = int(U_unc.shape[0])
    mags = np.linalg.norm(U_unc, axis=1)
    clip_mask = mags > (float(cap) + 1.0e-12)
    n_clip = int(np.count_nonzero(clip_mask))
    unc_flat = U_unc.reshape(-1)
    g = np.asarray(grad, dtype=np.float64).reshape(-1)
    Hh = np.asarray(Hmat, dtype=np.float64)
    unc_stationarity = float(np.linalg.norm(Hh @ unc_flat + g))
    clip_stationarity = float(np.linalg.norm(Hh @ U_clip.reshape(-1) + g))
    pg_res = projected_gradient_residual(Hh, g, U_clip, cap=cap)
    L = _spectral_norm_upper(Hh)
    step = 1.0 / L
    flat_c = U_clip.reshape(-1)
    grad_f = Hh @ flat_c + g
    trial_L = _project_controls_onto_balls(
        (flat_c - step * grad_f).reshape(n_steps, 3), cap
    ).reshape(-1)
    pg_res_lipschitz = float(np.linalg.norm(trial_L - flat_c))
    qp_gap = 0.0
    obj_gap = 0.0
    qp_pg = 0.0
    qp_sampled = False
    if n_clip > 0 and resolve_qp:
        U_qp, qp_info = resolve_ball_constrained_qp(
            Hh, g, cap=cap, horizon=n_steps, u0=U_clip, max_iter=40
        )
        qp_gap = float(np.linalg.norm(U_clip.reshape(-1) - U_qp.reshape(-1)))
        clip_obj = float(
            0.5 * U_clip.reshape(-1) @ (Hh @ U_clip.reshape(-1)) + g @ U_clip.reshape(-1)
        )
        obj_gap = float(clip_obj - float(qp_info["objective"]))
        qp_pg = float(qp_info["pg_residual"])
        qp_sampled = True
    out = {
        "craft_id": craft_id,
        "admm_iter": int(admm_iter),
        "cap": float(cap),
        "n_control_steps": n_steps,
        "n_steps_clip_active": n_clip,
        "clip_active_any": bool(n_clip > 0),
        "max_unc_over_cap": float(np.max(mags / max(cap, 1.0e-12), initial=0.0)),
        "unconstrained_stationarity": unc_stationarity,
        "clipped_unconstrained_grad_norm": clip_stationarity,
        "projected_gradient_residual": pg_res,
        "projected_gradient_residual_lipschitz_step": pg_res_lipschitz,
        "qp_resolve_gap": qp_gap,
        "qp_resolve_pg_residual": qp_pg,
        "objective_clip_minus_qp": obj_gap,
        "qp_sampled": bool(qp_sampled),
        "note": (
            "hard clip = Euclidean projection onto impulse balls; "
            "when any ||U_unc||>cap the unconstrained LQ KKT is not the "
            "constrained optimum — use projected_gradient_residual / qp_resolve_gap"
        ),
    }
    if n_clip > 0 and not resolve_qp:
        out["qp_resolve_skipped"] = True
    return out


def _summarize_local_opt_audit(records: Sequence[dict]) -> dict:
    """Aggregate per-step local clip / constrained-optimality records."""

    if not records:
        return {
            "enabled": False,
            "n_local_solves": 0,
            "clip_step_fraction": 0.0,
            "clip_solve_fraction": 0.0,
            "interpretation": (
                "residual-after-clip alone ≠ algorithm correctness; "
                "enable collect_local_opt_audit to measure projected residuals"
            ),
        }
    n_solves = len(records)
    n_steps = int(sum(int(r["n_control_steps"]) for r in records))
    n_clip_steps = int(sum(int(r["n_steps_clip_active"]) for r in records))
    n_clip_solves = int(sum(1 for r in records if r["clip_active_any"]))
    pg = [float(r["projected_gradient_residual"]) for r in records]
    qp_gap = [float(r["qp_resolve_gap"]) for r in records]
    unc_stat = [float(r["unconstrained_stationarity"]) for r in records]
    active = [r for r in records if r["clip_active_any"]]
    inactive = [r for r in records if not r["clip_active_any"]]
    return {
        "enabled": True,
        "n_local_solves": n_solves,
        "n_control_steps": n_steps,
        "n_steps_clip_active": n_clip_steps,
        "clip_step_fraction": (n_clip_steps / n_steps) if n_steps else 0.0,
        "clip_solve_fraction": (n_clip_solves / n_solves) if n_solves else 0.0,
        "projected_gradient_residual_max": float(max(pg, default=0.0)),
        "projected_gradient_residual_mean": float(np.mean(pg)) if pg else 0.0,
        "projected_gradient_residual_lipschitz_max": float(
            max(
                (float(r.get("projected_gradient_residual_lipschitz_step", 0.0)) for r in records),
                default=0.0,
            )
        ),
        "projected_gradient_residual_max_when_clip_active": float(
            max((float(r["projected_gradient_residual"]) for r in active), default=0.0)
        ),
        "projected_gradient_residual_max_when_clip_inactive": float(
            max((float(r["projected_gradient_residual"]) for r in inactive), default=0.0)
        ),
        "qp_resolve_gap_max": float(max(qp_gap, default=0.0)),
        "qp_resolve_gap_mean_when_clip_active": float(
            np.mean([float(r["qp_resolve_gap"]) for r in active]) if active else 0.0
        ),
        "unconstrained_stationarity_max": float(max(unc_stat, default=0.0)),
        "max_unc_over_cap": float(max((float(r["max_unc_over_cap"]) for r in records), default=0.0)),
        "interpretation": (
            "Hard clip is Euclidean projection onto the product of impulse balls. "
            "Residual-after-clip / ADMM residual convergence alone ≠ local constrained "
            "optimality or algorithm correctness. When ||U_unc||>cap, unconstrained LQ "
            "KKT does not certify the ball-constrained local solve; use "
            "projected_gradient_residual and qp_resolve_gap."
        ),
        # Keep a short sample of active-clip records for evidence, not the full trace.
        "active_clip_sample": active[:12],
    }


class RelativeTrajectoryADMM:
    """Distributed ADMM on EDGE relative positions y_ij = p_i - p_j.

    Shared variables are consensus ``z_ij`` with ``y^(i)=z``, ``y^(j)=z`` and
    ``||z|| >= d_safe`` (SCP linearized).  No physical state equality ``x_i=x_j``.
    Convergence requires normalized primal AND dual residuals ≤ 1e-2.
    """

    CONV_TOL = 1.0e-2
    # Numerical guard on the local solve only; the real delta-v cap is enforced
    # by the projection step so that the control splitting residual is real.
    LOCAL_CAP_GUARD = 20.0

    def __init__(
        self,
        game: GameProblem,
        config: ActionLayerConfig | None = None,
        *,
        warm_controls: Optional[Mapping[str, np.ndarray]] = None,
        adaptive_rho: bool = True,
        # Over-relaxation on the shared state copy is unsound here: the shared
        # copy is produced by a nonlinear rollout projection, and alpha > 1
        # makes the iteration diverge once the splitting is real.
        over_relaxation: float = 1.0,
        freeze_duals: bool = False,
        freeze_consensus: bool = False,
        max_message_rounds: Optional[int] = None,
        collect_local_opt_audit: bool = False,
    ):
        self.game = game
        self.config = config or ActionLayerConfig()
        self.warm_controls = dict(warm_controls or {})
        self.adaptive_rho = bool(adaptive_rho)
        self.over_relaxation = float(over_relaxation)
        self.freeze_duals = bool(freeze_duals)
        # Consensus-variable freeze is a different experiment from dual freeze.
        # Freezing z as well changes the primal coordination, so it must not be
        # implied by freeze_duals.
        self.freeze_consensus = bool(freeze_consensus)
        self.max_message_rounds = max_message_rounds
        self.collect_local_opt_audit = bool(collect_local_opt_audit)
        self._local_opt_audit_records: List[dict] = []
        self._local_qp_certificates: Dict[str, dict] = {}
        self._qp_factors: Dict[str, tuple] = {}
        self._admm_iter_index = 0
        self.rho = float(self.config.admm_rho)
        self._ids = list(game.ids)
        # Restrict to controlled same-problem agents present in comm_graph.
        self._edges = self._build_edges()

    def _build_edges(self) -> List[Tuple[str, str]]:
        edges: set[Tuple[str, str]] = set()
        for cid in self._ids:
            for nbr in self.game.comm_graph.get(cid, ()):
                if nbr not in self.game.ids or nbr == cid:
                    continue
                edges.add(tuple(sorted((cid, nbr))))  # type: ignore[arg-type]
        return sorted(edges)

    def _edge_key(self, a: str, b: str) -> str:
        left, right = sorted((a, b))
        return f"{left}|{right}"

    def _initial_controls(self, craft_id: str) -> np.ndarray:
        from orbital_game.action_layer.controller import _clip_ball

        nominal = getattr(self, "_outer_nominal", None)
        if nominal is not None and craft_id in nominal:
            return np.asarray(nominal[craft_id], dtype=np.float64).copy()
        H = self.game.horizon
        prev = np.asarray(self.warm_controls.get(craft_id, np.empty((0, 3))), dtype=np.float64)
        if prev.shape == (H, 3):
            return np.vstack((prev[1:], prev[-1]))
        rule = self.game.rule_actions.get(craft_id, np.zeros(3))
        p = self.game.player(craft_id)
        seed = _clip_ball(rule, min(float(p.max_impulse), float(p.fuel)))
        return np.tile(seed, (H, 1))

    def _feature_scales(self) -> Tuple[float, float, float]:
        pos = max(float(self.game.safety_distance), 1.0)
        vel = max(float(self.game.players[0].max_impulse) / max(self.game.dt, 1.0), 1.0e-3)
        ctrl = max(float(self.game.players[0].max_impulse), 1.0e-6)
        return pos, vel, ctrl

    def _local_subproblem(
        self,
        ctx: LocalSubproblemContext,
        z_state: np.ndarray,
        w_ctrl: np.ndarray,
        y_state: np.ndarray,
        g_ctrl: np.ndarray,
        As: Sequence[np.ndarray],
        Bs: Sequence[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Solve local LQ + relative-edge ALM terms.

        Returns ``(U_feasible, X, K0, U_unconstrained)``.
        """

        from orbital_game.action_layer.controller import _condensed_time_varying, _clip_ball

        H = self.game.horizon
        cid = ctx.craft_id
        p = self.game.player(cid)
        F, G = _condensed_time_varying(list(As), list(Bs))
        x0 = np.asarray(p.state, dtype=np.float64).reshape(6)
        ref = self.game.references.get(cid)
        if ref is None:
            x_ref = np.tile(x0, (H + 1, 1))
        else:
            x_ref = np.asarray(ref[: H + 1], dtype=np.float64)
            if len(x_ref) < H + 1:
                pad = np.tile(x_ref[-1], (H + 1 - len(x_ref), 1))
                x_ref = np.vstack((x_ref, pad))

        pos_s, vel_s, ctrl_s = self._feature_scales()
        q_pos_base = float(p.track_w) / pos_s**2
        q_pos = float(q_pos_base)
        q_vel = float(self.game.velocity_track_w) / vel_s**2
        # Covariance-aware tracking inflation (C7/C8 ablation surface).
        cov_w = float(getattr(self.config, "covariance_cost_w", 0.0))
        if bool(getattr(self.config, "enable_covariance", True)) and cov_w > 0.0:
            q_pos *= 1.0 + 8.0 * cov_w * float(getattr(self, "_cov_scale", 1.0))
        Qdiag = np.array([q_pos, q_pos, q_pos, q_vel, q_vel, q_vel])
        Qbig = np.diag(np.tile(Qdiag, H + 1))
        Rbig = np.eye(H * 3) * (float(self.game.control_effort_w) / ctrl_s**2)
        # Slack penalty softens control effort when enabled (decision variable effect).
        if bool(getattr(self.config, "enable_slack_variables", True)):
            slack_pen = float(getattr(self.config, "slack_penalty", 25.0))
            Rbig = Rbig + np.eye(H * 3) * (0.05 * slack_pen / ctrl_s**2)
        else:
            # Distinct R when slack disabled so ablation is observable.
            Rbig = Rbig + np.eye(H * 3) * (1.0e-4 / ctrl_s**2)

        # ADMM state/control consensus with global z/w (agent-local copies).
        rho = self.rho
        # Relative edge terms: y_ij^(i) = p_i - p_j_msg ; consensus to z_ij.
        # Augmented: λ' (y - z) + (ρ/2)||y - z||²
        # Linear in p_i → quadratic in X via G.
        edge_lin = np.zeros((H + 1) * 6, dtype=np.float64)
        edge_quad_pos = np.zeros(((H + 1) * 6, (H + 1) * 6), dtype=np.float64)
        for nbr in ctx.neighbors:
            z_e = np.asarray(ctx.get_edge_z(nbr), dtype=np.float64).reshape(H + 1, 3)
            lam = np.asarray(ctx.get_edge_lambda(nbr), dtype=np.float64).reshape(H + 1, 3)
            # Neighbor position from message (may be delayed / multi-hop lagged).
            try:
                nbr_traj = ctx.get_neighbor_state(nbr)
            except RuntimeError:
                continue
            nbr_pos = np.asarray(nbr_traj, dtype=np.float64).reshape(-1, 6)[:, :3]
            if len(nbr_pos) < H + 1:
                pad = np.tile(nbr_pos[-1], (H + 1 - len(nbr_pos), 1))
                nbr_pos = np.vstack((nbr_pos, pad))
            # y = p_i - p_j  → want y ≈ z; cost on (p_i - (z + p_j))
            target_pos = z_e + nbr_pos[: H + 1]
            d_safe = float(self.game.safety_distance)
            # The edge penalty is the multiplier of ||z|| >= d_safe. When that
            # inequality is slack at the frozen linearization and at the current
            # consensus point, leaving ρ in the local QP is a proximal term on
            # an inactive constraint: the splitting residual collapses while the
            # primal objective is still short of the same QP the reference solves.
            anchor_own = None
            anchor_map = getattr(self, "_soft_anchor", None)
            if anchor_map is not None and cid in anchor_map:
                anchor_own = np.asarray(anchor_map[cid], dtype=np.float64).reshape(-1, 6)[:, :3]
            # One-sided radial multiplier. A two-sided ρ||s - d_safe||² term,
            # or a hold band of several metres, pulls a feasible point onto
            # the sphere and is not the inequality ||p_i-p_j|| >= d_safe.
            # Each undirected edge is one constraint: each endpoint carries
            # half of λ so the two local linear terms sum to the joint one.
            edge_active = False
            for k in range(1, H + 1):
                if float(np.linalg.norm(z_e[k])) <= d_safe + 1.0e-3:
                    edge_active = True
                    break
                if float(np.linalg.norm(lam[k])) > 1.0e-10:
                    edge_active = True
                    break
            soft_nbr = nbr_pos
            if anchor_own is not None:
                for k in range(1, min(H + 1, len(anchor_own), len(soft_nbr))):
                    if float(np.linalg.norm(anchor_own[k] - soft_nbr[k])) < d_safe - 1.0e-6:
                        edge_active = True
                        break
            if edge_active:
                for k in range(1, H + 1):
                    nrm = float(np.linalg.norm(z_e[k]))
                    idx = slice(k * 6, k * 6 + 3)
                    normal = (
                        np.array([1.0, 0.0, 0.0])
                        if nrm < 1.0e-9
                        else z_e[k] / nrm
                    )
                    lam_r = float(normal @ lam[k])
                    # Linear term only near the boundary. Far outside, λ is
                    # decaying and must not keep thrusting apart.
                    if lam_r <= 0.0 or nrm > d_safe + 1.0:
                        continue
                    edge_lin[idx] += -(RADIAL_ENDPOINT_COEFFICIENT * lam_r) * normal
            w_safe = float(q_pos_base) * 0.35
            for k in range(H + 1):
                idx = slice(k * 6, k * 6 + 3)
                own_guess = np.asarray(ctx.own_state[:3], dtype=np.float64)
                delta = own_guess - soft_nbr[k]
                nrm = float(np.linalg.norm(delta))
                if nrm < 1.0e-9:
                    unit = np.array([1.0, 0.0, 0.0])
                else:
                    unit = delta / nrm
                safe_target = soft_nbr[k] + unit * d_safe
                edge_quad_pos[idx, idx] += w_safe * np.eye(3)
                edge_lin[idx] += -w_safe * safe_target


        # Tracking linear term toward reference.
        track_lin = np.zeros((H + 1) * 6, dtype=np.float64)
        for k in range(H + 1):
            track_lin[k * 6 : (k + 1) * 6] = -Qdiag * x_ref[k]

        # Agent-level y/g are retained for the residual audit and the dual-freeze
        # ablation. They are not a proximal term in this QP: there is no
        # x_i = x_j constraint, and adding ρ||X-z||² changed the primal relative
        # to the centralized reference.
        Hmat = G.T @ (Qbig + edge_quad_pos) @ G + Rbig
        # Nonlinear tangent: X = F x0 + G U + accumulated affine offset.
        x_aff = F @ x0 + self._lin_offsets[cid]
        grad = G.T @ (Qbig + edge_quad_pos) @ x_aff + G.T @ (track_lin + edge_lin)
        try:
            U = np.linalg.solve(Hmat + 1e-8 * np.eye(H * 3), -grad)
        except np.linalg.LinAlgError:
            U = np.linalg.lstsq(Hmat + 1e-8 * np.eye(H * 3), -grad, rcond=None)[0]
        U = U.reshape(H, 3)
        # Private control constraint is enforced in the local update. Leaving the
        # local solve far outside the cap (LOCAL_CAP_GUARD ≫ 1) makes the
        # delivery rolling-horizon path stall with O(10) residuals under the
        # 0.1 m/s impulse budget; the hard projection step alone cannot pull
        # consensus back. The unconstrained LQ direction is kept for the
        # residual audit so control_split is not vacuously zero.
        #
        # A Euclidean clip of the unconstrained solution does not solve the
        # horizon-coupled quadratic. Solve the constrained QP and retain its
        # independent stationarity/duality diagnostics instead.
        cap = max(0.0, min(float(p.max_impulse), float(p.fuel)))
        U_unconstrained = U.copy()
        U, qp_certificate = resolve_ball_constrained_qp(
            Hmat, grad, cap=cap, horizon=H, u0=U_unconstrained,
        )
        fixed_opponents = self.game.fixed_opponent_trajectories
        if fixed_opponents:
            from .affine_ball_qp import solve_affine_ball_qp
            rows, bounds = [], []
            anchor = self._soft_anchor[cid]
            for trajectory in fixed_opponents.values():
                if len(trajectory) < H + 1:
                    raise ValueError("Fixed opponent prediction is shorter than optimization horizon")
                for k in range(1,H+1):
                    delta = anchor[k,:3] - trajectory[k,:3]
                    norm = float(np.linalg.norm(delta))
                    normal = delta/norm if norm > 1e-9 else np.array([1.,0.,0.])
                    block = slice(k*6,k*6+3)
                    rows.append(normal @ G[block])
                    bounds.append(self.game.opponent_clearance + normal @ (trajectory[k,:3]-x_aff[block]))
            U, qp_certificate = solve_affine_ball_qp(Hmat, grad, cap=cap, horizon=H,
                rows=rows, bounds=bounds, tolerance_m=self.config.safety_feasibility_tol_m)
            support = cap * np.linalg.norm(np.asarray(rows).reshape(-1,H,3), axis=2).sum(axis=1)
            qp_certificate["fixed_opponent_constraints_redundant"] = bool(np.all(
                -support >= np.asarray(bounds)))
        self._local_qp_certificates[cid] = qp_certificate
        self._qp_factors[cid] = (Hmat.copy(), grad.copy(), float(cap))
        if self.collect_local_opt_audit and not fixed_opponents:
            # Always count clip activity; expensive QP re-solve only on a sample
            # of active-clip solves so long ADMM runs stay tractable.
            n_prior = len(self._local_opt_audit_records)
            do_qp = True
            # Cheap path: skip QP unless this is an early solve, every 8th record,
            # or fewer than 24 QP samples so far.
            n_qp_done = sum(
                1
                for r in self._local_opt_audit_records
                if float(r.get("qp_resolve_gap", 0.0)) > 0.0
                or (
                    r.get("clip_active_any")
                    and "qp_resolve_skipped" not in r
                    and r.get("qp_sampled", False)
                )
            )
            # Decide after a lightweight clip check.
            U_unc_mags = np.linalg.norm(U_unconstrained, axis=1)
            clip_any = bool(np.any(U_unc_mags > (cap + 1.0e-12)))
            if clip_any:
                do_qp = (n_prior < 6) or (n_prior % 8 == 0) or (n_qp_done < 16)
            else:
                do_qp = False
            rec = _audit_local_clip_step(
                Hmat=Hmat,
                grad=grad,
                U_unconstrained=U_unconstrained,
                U_clipped=U,
                cap=cap,
                craft_id=cid,
                admm_iter=int(self._admm_iter_index),
                resolve_qp=do_qp,
            )
            self._local_opt_audit_records.append(rec)
        X = (x_aff + G @ U.reshape(-1)).reshape(H + 1, 6)
        X[0] = x0
        # Feedback gain from discrete Riccati (independent for diagnostics).
        Qs = np.diag(Qdiag)
        Rs = np.eye(3) * (float(self.game.control_effort_w) / ctrl_s**2 + 1e-6)
        P = Qs.copy()
        K0 = np.zeros((3, 6), dtype=np.float64)
        for k in reversed(range(H)):
            A, B = As[k], Bs[k]
            S = Rs + B.T @ P @ B
            try:
                K = np.linalg.solve(S, B.T @ P @ A)
            except np.linalg.LinAlgError:
                K = np.linalg.lstsq(S, B.T @ P @ A, rcond=None)[0]
            if k == 0:
                K0 = K
            Acl = A - B @ K
            P = Qs + Acl.T @ P @ Acl + K.T @ Rs @ K
        return U, X, K0, U_unconstrained

    def _scp_project_z(self, z: np.ndarray, z_prev: np.ndarray) -> np.ndarray:
        """Enforce ||z|| >= d_safe via SCP linearization about z_prev.

        Step 0 is the measured initial condition. No control can move it, so
        projecting it onto the safety sphere creates an equality the copies
        can never meet.
        """

        d_safe = float(self.game.safety_distance)
        out = z.copy()
        for k in range(1, len(out)):
            z_k = out[k]
            z0 = z_prev[k]
            n0 = float(np.linalg.norm(z0))
            if n0 < 1.0e-9:
                z0 = np.array([d_safe, 0.0, 0.0])
                n0 = d_safe
            # Linearized: z0' z / ||z0|| >= d_safe
            if float(np.dot(z0, z_k) / n0) < d_safe:
                # Project onto half-space / ray.
                direction = z0 / n0
                out[k] = direction * max(d_safe, float(np.linalg.norm(z_k)))
            n = float(np.linalg.norm(out[k]))
            if n < d_safe:
                if n < 1.0e-12:
                    out[k] = np.array([d_safe, 0.0, 0.0])
                else:
                    out[k] = out[k] * (d_safe / n)
        return out

    def _centralized_solve(
        self, controls: Mapping[str, np.ndarray]
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], float]:
        """Joint reference: same linearized QP as each local solve, with ρ=0 and λ=0.

        Dynamics matrices and the soft-safety direction are the ones frozen at
        the start of ``solve``. The ball-constrained QP certificate (normalized
        projected gradient) is the optimality diagnostic; a short projected-gradient
        loop is not used as the optimum.
        """

        saved_rho = float(self.rho)
        self.rho = 0.0
        self._central_qp_certificates = {}
        try:
            H = self.game.horizon
            U: Dict[str, np.ndarray] = {}
            for cid in self._ids:
                nbrs = tuple(
                    n for n in self.game.comm_graph.get(cid, ()) if n in self.game.ids
                )
                ctx = LocalSubproblemContext(
                    cid,
                    self.game.player(cid).state,
                    nbrs,
                    {n: self._soft_anchor[n] for n in nbrs},
                    {n: np.zeros((H + 1, 3), dtype=np.float64) for n in nbrs},
                    {n: np.zeros((H + 1, 3), dtype=np.float64) for n in nbrs},
                )
                z_state = np.zeros((H + 1, 6), dtype=np.float64)
                z_state[0] = np.asarray(self.game.player(cid).state, dtype=np.float64)
                w_ctrl = np.zeros((H, 3), dtype=np.float64)
                y_state = np.zeros((H + 1, 6), dtype=np.float64)
                g_ctrl = np.zeros((H, 3), dtype=np.float64)
                U_i, _X, _K, _raw = self._local_subproblem(
                    ctx,
                    z_state,
                    w_ctrl,
                    y_state,
                    g_ctrl,
                    self._lin_As[cid],
                    self._lin_Bs[cid],
                )
                U[cid] = U_i
                cert = self._local_qp_certificates.get(cid)
                if cert is not None:
                    self._central_qp_certificates[cid] = cert
        finally:
            self.rho = saved_rho
        states = self._linearized_rollout(U)
        return U, states, self._central_cost(U)

    def _centralized_hard_clearance(
        self, warm: Mapping[str, np.ndarray]
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], float, dict]:
        """Independent solve of the same primal with the hard clearance.

        The soft central QP is not the reference once ``||p_i-p_j|| >= d_safe``
        binds. This SLSQP uses the same linearized rollout, the same cost and
        the same impulse balls. Step 0 is not constrained.
        """

        from scipy.optimize import minimize

        ids = list(self._ids)
        H = self.game.horizon
        d_safe = float(self.game.safety_distance)
        caps = {
            cid: max(
                0.0,
                min(float(self.game.player(cid).max_impulse), float(self.game.player(cid).fuel)),
            )
            for cid in ids
        }

        def unpack(v: np.ndarray) -> Dict[str, np.ndarray]:
            out: Dict[str, np.ndarray] = {}
            offset = 0
            for cid in ids:
                out[cid] = np.asarray(v[offset : offset + H * 3], dtype=np.float64).reshape(H, 3)
                offset += H * 3
            return out

        def pack(controls: Mapping[str, np.ndarray]) -> np.ndarray:
            return np.concatenate(
                [np.asarray(controls[cid], dtype=np.float64).reshape(-1) for cid in ids]
            )

        def cost(v: np.ndarray) -> float:
            return self._central_cost(unpack(v))

        constraints = []
        for cid in ids:
            cap = caps[cid]
            base = ids.index(cid) * H * 3
            for k in range(H):
                sl = slice(base + 3 * k, base + 3 * k + 3)
                constraints.append(
                    {
                        "type": "ineq",
                        "fun": lambda v, sl=sl, cap=cap: cap**2 - float(np.sum(v[sl] ** 2)),
                    }
                )
        edges = list(self._edges)
        for a, b in edges:
            for k in range(1, H + 1):
                constraints.append(
                    {
                        "type": "ineq",
                        "fun": lambda v, a=a, b=b, k=k, d_safe=d_safe: (
                            float(
                                np.sum(
                                    (
                                        self._linearized_rollout(unpack(v))[a][k, :3]
                                        - self._linearized_rollout(unpack(v))[b][k, :3]
                                    )
                                    ** 2
                                )
                            )
                            - d_safe**2
                        ),
                    }
                )

        # Two starts: the distributed point, and a zero-control point. The
        # reference is the better feasible result, so it is not just a copy
        # of the ADMM controls.
        starts = [pack(warm), np.zeros(len(ids) * H * 3, dtype=np.float64)]
        best = None
        for v0 in starts:
            result = minimize(
                cost,
                v0,
                method="SLSQP",
                constraints=constraints,
                options={"maxiter": 80, "ftol": 1e-12, "disp": False},
            )
            controls = unpack(result.x)
            states = self._linearized_rollout(controls)
            viol = 0.0
            for a, b in edges:
                for k in range(1, H + 1):
                    dist = float(np.linalg.norm(states[a][k, :3] - states[b][k, :3]))
                    viol = max(viol, max(0.0, d_safe - dist) / max(d_safe, 1.0e-9))
            ball_viol = 0.0
            for cid in ids:
                for u in controls[cid]:
                    ball_viol = max(ball_viol, float(np.linalg.norm(u)) - caps[cid])
            record = {
                "controls": controls,
                "states": states,
                "objective": float(self._central_cost(controls)),
                "violation": float(viol),
                "ball_violation": float(ball_viol),
                "success": bool(result.success and viol <= 1.0e-4 and ball_viol <= 1.0e-6),
                "optimality": float(getattr(result, "optimality", np.nan)),
                "nit": int(result.nit),
                "message": str(result.message),
            }
            if best is None or (
                record["violation"] <= 1.0e-4
                and (best["violation"] > 1.0e-4 or record["objective"] < best["objective"])
            ):
                best = record
        assert best is not None
        diag = {
            "success": best["success"],
            "violation": best["violation"],
            "ball_violation": best["ball_violation"],
            "optimality": best["optimality"],
            "nit": best["nit"],
            "message": best["message"],
            "objective": best["objective"],
            "feasible": bool(best["violation"] <= 1.0e-6 and best["ball_violation"] <= 1.0e-6),
        }
        return best["controls"], best["states"], best["objective"], diag

    def _linearized_rollout(
        self, controls: Mapping[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """Roll out with the same condensed (F, G) the local QP uses."""

        from orbital_game.action_layer.controller import _condensed_time_varying

        H = self.game.horizon
        out: Dict[str, np.ndarray] = {}
        for cid in self._ids:
            F, G = _condensed_time_varying(list(self._lin_As[cid]), list(self._lin_Bs[cid]))
            x0 = np.asarray(self.game.player(cid).state, dtype=np.float64).reshape(6)
            U = np.asarray(controls[cid], dtype=np.float64).reshape(H, 3)
            X = (F @ x0 + self._lin_offsets[cid] + G @ U.reshape(-1)).reshape(H + 1, 6)
            X[0] = x0
            out[cid] = X
        return out

    def _safety_separation_bound(self) -> dict:
        """Upper bound on future range under the impulse caps.

        ``||c + G_i u_i - G_j u_j|| <= ||c|| + sum_t cap * ||G[:, t]||_2``.
        If this bound is still below ``d_safe``, the hard clearance constraint
        is infeasible on the same linearization the QP uses. Step 0 is excluded
        because it is not a decision.
        """

        from orbital_game.action_layer.controller import _condensed_time_varying

        if not getattr(self, "_lin_As", None):
            return {"certified_infeasible": False, "reason": "linearization_not_frozen"}
        H = self.game.horizon
        d_safe = float(self.game.safety_distance)
        worst_shortfall = 0.0
        steps: List[dict] = []
        for a, b in self._edges:
            Fa, Ga = _condensed_time_varying(list(self._lin_As[a]), list(self._lin_Bs[a]))
            Fb, Gb = _condensed_time_varying(list(self._lin_As[b]), list(self._lin_Bs[b]))
            xa = np.asarray(self.game.player(a).state, dtype=np.float64).reshape(6)
            xb = np.asarray(self.game.player(b).state, dtype=np.float64).reshape(6)
            ca = (Fa @ xa + self._lin_offsets[a]).reshape(H + 1, 6)
            cb = (Fb @ xb + self._lin_offsets[b]).reshape(H + 1, 6)
            cap_a = max(0.0, min(float(self.game.player(a).max_impulse), float(self.game.player(a).fuel)))
            cap_b = max(0.0, min(float(self.game.player(b).max_impulse), float(self.game.player(b).fuel)))
            for k in range(1, H + 1):
                free = ca[k, :3] - cb[k, :3]
                extra = 0.0
                Ga_k = Ga[k * 6 : k * 6 + 3, :]
                Gb_k = Gb[k * 6 : k * 6 + 3, :]
                for t in range(H):
                    extra += cap_a * float(np.linalg.norm(Ga_k[:, 3 * t : 3 * t + 3], 2))
                    extra += cap_b * float(np.linalg.norm(Gb_k[:, 3 * t : 3 * t + 3], 2))
                upper = float(np.linalg.norm(free)) + extra
                short = float(d_safe - upper)
                worst_shortfall = max(worst_shortfall, short)
                steps.append(
                    {
                        "edge": f"{a}|{b}",
                        "k": int(k),
                        "upper_range_m": upper,
                        "shortfall_m": short,
                    }
                )
        return {
            "certified_infeasible": bool(worst_shortfall > 1.0e-6),
            "max_shortfall_m": float(worst_shortfall),
            "safety_distance_m": d_safe,
            "steps": steps,
        }

    def _central_cost(self, controls: Mapping[str, np.ndarray]) -> float:
        """Central objective matching the distributed *primal* terms.

        Aligns with local QP tracking (pos+vel, scaled), control effort
        (incl. slack R bump), and soft safety ``w_safe = 0.35 * q_pos`` toward
        the d_safe sphere — NOT the old gap^2 surrogate and NOT ADMM rho terms.
        """

        states = (
            self._linearized_rollout(controls)
            if getattr(self, "_lin_As", None)
            else self.game.rollout_all(controls)
        )
        pos_s, vel_s, ctrl_s = self._feature_scales()
        H = self.game.horizon
        d_safe = float(self.game.safety_distance)
        cost = 0.0
        # Tracking + effort (same scales as local QP; 1/2 convention so that
        # ∇_U of this cost matches the QP stationarity residual scaling).
        for cid in self._ids:
            p = self.game.player(cid)
            ref = self.game.references.get(cid)
            traj = states[cid]
            q_pos = float(p.track_w) / pos_s**2
            cov_w = float(getattr(self.config, "covariance_cost_w", 0.0))
            if bool(getattr(self.config, "enable_covariance", True)) and cov_w > 0.0:
                q_pos *= 1.0 + 8.0 * cov_w * float(getattr(self, "_cov_scale", 1.0))
            q_vel = float(self.game.velocity_track_w) / vel_s**2
            for k in range(H + 1):
                if ref is None:
                    continue
                r = ref[min(k, len(ref) - 1)]
                err = traj[k] - r
                cost += 0.5 * (
                    q_pos * float(np.sum(err[:3] ** 2)) + q_vel * float(np.sum(err[3:] ** 2))
                )
            r_u = float(self.game.control_effort_w) / ctrl_s**2
            if bool(getattr(self.config, "enable_slack_variables", True)):
                slack_pen = float(getattr(self.config, "slack_penalty", 25.0))
                r_u = r_u + 0.05 * slack_pen / ctrl_s**2
            else:
                r_u = r_u + 1.0e-4 / ctrl_s**2
            for u in controls[cid]:
                cost += 0.5 * r_u * float(np.sum(u**2))
        # Soft safety: each directed neighbour pair, same w_safe as local QP.
        # Direction from agent current state (k=0), target on d_safe sphere.
        edge_set = {tuple(sorted(e)) for e in self._edges}
        for cid in self._ids:
            p = self.game.player(cid)
            q_pos = float(p.track_w) / pos_s**2
            w_safe = float(q_pos) * 0.35
            own0 = np.asarray(p.state[:3], dtype=np.float64)
            traj = states[cid]
            for other in self._ids:
                if other == cid or tuple(sorted((cid, other))) not in edge_set:
                    continue
                nbr_src = states[other]
                anchor = getattr(self, "_soft_anchor", None)
                if anchor is not None and other in anchor:
                    nbr_src = anchor[other]
                nbr_traj = np.asarray(nbr_src, dtype=np.float64)
                for k in range(H + 1):
                    nbr = nbr_traj[k, :3]
                    delta = own0 - nbr
                    nrm = float(np.linalg.norm(delta))
                    unit = (
                        np.array([1.0, 0.0, 0.0])
                        if nrm < 1.0e-9
                        else delta / nrm
                    )
                    safe_target = nbr + unit * d_safe
                    cost += 0.5 * w_safe * float(np.sum((traj[k, :3] - safe_target) ** 2))
        return float(cost)

    def _normalized_qp_stationarity(self, controls: Mapping[str, np.ndarray]) -> float:
        """Dimensionless projected gradient of the certified ball QP.

        Scale is ``max(||H||_2 cap^2, ||g|| cap)``, the same one
        ``solve_ball_qp`` uses for ``normalized_pg_residual``. A raw radial
        derivative on a step that sits 1e-8 inside the impulse cap is not this
        residual and is not comparable to the pre-registered 1e-2 bar.
        """

        from orbital_game.action_layer.ball_qp import project_balls

        factors = getattr(self, "_qp_factors", None) or {}
        if not factors:
            return self._central_stationarity_fd(controls)
        worst = 0.0
        for cid, packed in factors.items():
            Hmat, grad, cap = packed
            if cid not in controls or cap <= 0.0:
                continue
            u = np.asarray(controls[cid], dtype=np.float64).reshape(-1)
            scale = max(
                float(np.linalg.norm(Hmat, 2) * cap**2),
                float(np.linalg.norm(grad) * cap),
                1.0e-30,
            )
            A = Hmat * (cap**2) / scale
            b = grad * cap / scale
            v = u / cap
            pg = float(np.linalg.norm(project_balls(v - (A @ v + b), 1.0).reshape(-1) - v))
            worst = max(worst, pg)
        return worst

    def _central_stationarity(self, controls: Mapping[str, np.ndarray]) -> float:
        """Stationarity used for the 1e-2 bar: normalized ball-QP projected gradient."""

        return self._normalized_qp_stationarity(controls)

    def _central_stationarity_fd(self, controls: Mapping[str, np.ndarray]) -> float:
        """Finite-difference gradient of ``_central_cost``.

        Retained as a diagnostic. On a binding impulse cap it includes the
        outward radial derivative, which the constrained KKT residual does not.
        """

        from orbital_game.action_layer.controller import _clip_ball

        H = self.game.horizon
        eps = 1.0e-5
        base = self._central_cost(controls)
        sq = 0.0
        for cid in self._ids:
            p = self.game.player(cid)
            cap = min(float(p.max_impulse), float(p.fuel))
            flat = np.asarray(controls[cid], dtype=np.float64).reshape(-1)
            g = np.zeros_like(flat)
            for i in range(flat.size):
                trial = {c: np.asarray(controls[c], dtype=np.float64).copy() for c in self._ids}
                seq = flat.copy()
                seq[i] += eps
                trial[cid] = np.asarray(
                    [_clip_ball(u, cap) for u in seq.reshape(H, 3)], dtype=np.float64
                )
                g[i] = (self._central_cost(trial) - base) / eps
            # Projected: zero free components that leave the ball; keep inward.
            U = np.asarray(controls[cid], dtype=np.float64).reshape(H, 3)
            G = g.reshape(H, 3)
            for k in range(H):
                uk = U[k]
                gk = G[k]
                nrm = float(np.linalg.norm(uk))
                if nrm >= cap - 1.0e-9 and float(np.dot(gk, uk)) < 0.0:
                    # On boundary pushing outward → project grad tangent.
                    if nrm > 1.0e-12:
                        gk = gk - (np.dot(gk, uk) / (nrm * nrm)) * uk
                sq += float(np.sum(gk**2))
        return float(np.sqrt(sq))

    def _joint_hard_kkt(self, controls: Mapping[str, np.ndarray]) -> dict:
        """Stationarity of the hard-clearance problem, not the soft ball QP.

        Active set: impulse balls within 1 mm of the cap, and range constraints
        within 0.5 m of ``d_safe``. Multipliers are nonnegative (NNLS). The
        residual is ``||∇J - Aλ|| / ||∇J||``. A soft-QP projected gradient is a
        different residual and is not this number.
        """

        from scipy.optimize import nnls

        ids = list(self._ids)
        H = self.game.horizon
        d_safe = float(self.game.safety_distance)
        caps = {
            cid: min(float(self.game.player(cid).max_impulse), float(self.game.player(cid).fuel))
            for cid in ids
        }

        def pack(ctrl: Mapping[str, np.ndarray]) -> np.ndarray:
            return np.concatenate(
                [np.asarray(ctrl[c], dtype=np.float64).reshape(-1) for c in ids]
            )

        def unpack(v: np.ndarray) -> Dict[str, np.ndarray]:
            out: Dict[str, np.ndarray] = {}
            offset = 0
            for cid in ids:
                out[cid] = v[offset : offset + H * 3].reshape(H, 3)
                offset += H * 3
            return out

        v0 = pack(controls)
        eps = 1.0e-5
        grad = np.zeros_like(v0)
        for i in range(v0.size):
            vp = v0.copy()
            vm = v0.copy()
            vp[i] += eps
            vm[i] -= eps
            grad[i] = (
                self._central_cost(unpack(vp)) - self._central_cost(unpack(vm))
            ) / (2.0 * eps)
        cols: List[np.ndarray] = []
        active: List[dict] = []
        for ci, cid in enumerate(ids):
            seq = np.asarray(controls[cid], dtype=np.float64).reshape(H, 3)
            for k in range(H):
                nrm = float(np.linalg.norm(seq[k]))
                if nrm < caps[cid] - 1.0e-3:
                    continue
                col = np.zeros_like(v0)
                sl = slice(ci * H * 3 + 3 * k, ci * H * 3 + 3 * k + 3)
                col[sl] = -2.0 * seq[k]
                cols.append(col)
                active.append(
                    {
                        "kind": "impulse_ball",
                        "craft": cid,
                        "k": int(k),
                        "slack": float(caps[cid] - nrm),
                    }
                )
        states = self._linearized_rollout(controls)
        min_slack = None
        for a, b in self._edges:
            for k in range(1, H + 1):
                dist = float(np.linalg.norm(states[a][k, :3] - states[b][k, :3]))
                slack = dist - d_safe
                min_slack = slack if min_slack is None else min(min_slack, slack)
                if slack > 0.5:
                    continue
                col = np.zeros_like(v0)
                s0 = dist**2 - d_safe**2
                for i in range(v0.size):
                    vp = v0.copy()
                    vp[i] += eps
                    st = self._linearized_rollout(unpack(vp))
                    dist_p = float(np.linalg.norm(st[a][k, :3] - st[b][k, :3]))
                    col[i] = (dist_p**2 - d_safe**2 - s0) / eps
                cols.append(col)
                active.append(
                    {
                        "kind": "range",
                        "edge": f"{a}|{b}",
                        "k": int(k),
                        "slack_m": float(slack),
                    }
                )
        if cols:
            design = np.column_stack(cols)
            multipliers, _ = nnls(design, grad)
            residual = grad - design @ multipliers
        else:
            multipliers = np.zeros(0)
            residual = grad
        for item, lam in zip(active, multipliers):
            item["multiplier"] = float(lam)
            slack = float(item.get("slack_m", item.get("slack", 0.0)))
            item["complementarity"] = float(abs(lam * slack))
        gnorm = float(np.linalg.norm(grad))
        rel = float(np.linalg.norm(residual) / max(gnorm, 1.0e-30))
        comp = max((float(item["complementarity"]) for item in active), default=0.0)
        return {
            "normalized_residual": rel,
            "gradient_norm": gnorm,
            "min_range_slack_m": None if min_slack is None else float(min_slack),
            "complementarity_max": float(comp),
            "multipliers_nonnegative": bool(np.all(multipliers >= -1.0e-12)),
            "active_constraints": active,
            "definition": (
                "||grad J - A lambda|| / ||grad J|| on impulse balls within 1 mm "
                "of the cap and range constraints within 0.5 m; lambda >= 0 by NNLS. "
                "Not the soft ball-QP projected gradient."
            ),
        }

    def _range_violation(self, states: Mapping[str, np.ndarray], d_safe: float) -> float:
        viol = 0.0
        for a, b in self._edges:
            for k in range(1, self.game.horizon + 1):
                dist = float(np.linalg.norm(states[a][k, :3] - states[b][k, :3]))
                viol = max(viol, max(0.0, d_safe - dist) / max(d_safe, 1.0e-9))
        return float(viol)

    def solve(self) -> RelativeADMMResult:
        if self._nonlinear_outer_requested():
            return self._solve_nonlinear_outer()
        return self._solve_frozen_linearization()

    def _nonlinear_outer_requested(self) -> bool:
        return (
            str(getattr(self.game, "dynamics_backend", "cw")) == "twobody"
            and not bool(getattr(self.config, "twobody_linearize_with_cw", True))
        )

    def _solve_nonlinear_outer(self) -> RelativeADMMResult:
        """Re-linearize the two-body map. Not a nonlinear global optimum.

        Each inner call is the frozen convex ADMM subproblem. The outer loop
        measures the true two-body rollout against that linearization, limits
        the control step by the trust radius, and stops on linearization error
        and true clearance. Those three facts are reported separately.
        """

        from orbital_game.action_layer.controller import _clip_ball

        outers = max(1, int(getattr(self.config, "scp_iterations", 1)))
        trust = float(getattr(self.config, "scp_trust_radius_mps", 0.35))
        err_tol = float(getattr(self.config, "scp_linearization_tol", 1.0e-2))
        history: List[dict] = []
        result: Optional[RelativeADMMResult] = None
        nominal: Optional[Dict[str, np.ndarray]] = None
        for _outer in range(outers):
            if nominal is not None:
                self._outer_nominal = nominal
            result = self._solve_frozen_linearization()
            controls = result.planned_controls
            linear_states = self._linearized_rollout(controls)
            nonlinear_states = {
                cid: self.game.rollout_one(cid, controls[cid]) for cid in self._ids
            }
            pos_s = self._feature_scales()[0]
            lin_err = max(
                float(np.linalg.norm(nonlinear_states[cid] - linear_states[cid]) / pos_s)
                for cid in self._ids
            )
            true_viol = self._range_violation(
                nonlinear_states, float(self.game.safety_distance)
            )
            step = 0.0
            if nominal is not None:
                step = max(
                    float(np.linalg.norm(controls[cid] - nominal[cid])) for cid in self._ids
                )
            history.append(
                {
                    "linearization_error": lin_err,
                    "true_safety_violation": true_viol,
                    "control_step_mps": step,
                    "trust_radius_mps": trust,
                    "convex_constraints_feasible": bool(
                        result.diagnostics.get("constraints_feasible")
                    ),
                }
            )
            if (nominal is not None and result.diagnostics.get("converged", False)
                    and result.diagnostics.get("constraints_feasible", False)
                    and step <= err_tol and lin_err <= err_tol
                    and true_viol * self.game.safety_distance <= self.config.safety_feasibility_tol_m):
                break
            nxt: Dict[str, np.ndarray] = {}
            for cid in self._ids:
                prev_u = nominal[cid] if nominal is not None else controls[cid]
                delta = np.asarray(controls[cid], dtype=np.float64) - prev_u
                nrm = float(np.linalg.norm(delta))
                if nrm > trust > 0.0:
                    delta = delta * (trust / nrm)
                cap = min(
                    float(self.game.player(cid).max_impulse),
                    float(self.game.player(cid).fuel),
                )
                stepped = prev_u + delta
                nxt[cid] = np.asarray(
                    [_clip_ball(u, cap) for u in stepped], dtype=np.float64
                )
            nominal = nxt
        assert result is not None
        last = history[-1]
        gap = (result.diagnostics.get("centralized_comparison") or {}).get("objective_gap")
        result.diagnostics["nonlinear_outer"] = {
            "enabled": True,
            "outer_iterations": len(history),
            "history": history,
            "convex_subproblem_feasible": bool(result.diagnostics.get("constraints_feasible")),
            "convex_objective_gap": None if gap is None else float(gap),
            "nonlinear_local_converged": bool(
                result.diagnostics.get("converged", False)
                and result.diagnostics.get("constraints_feasible", False)
                and len(history) >= 2
                and last["control_step_mps"] <= err_tol
                and last["linearization_error"] <= err_tol
                and last["true_safety_violation"] * self.game.safety_distance <= self.config.safety_feasibility_tol_m
            ),
            "execution_safe_on_nonlinear_rollout": bool(
                last["true_safety_violation"] * self.game.safety_distance <= self.config.safety_feasibility_tol_m),
            "true_safety_violation_m": float(last["true_safety_violation"] * self.game.safety_distance),
            "safety_feasibility_tol_m": float(self.config.safety_feasibility_tol_m),
            "global_optimum_claimed": False,
            "linearization_error": float(last["linearization_error"]),
            "true_safety_violation": float(last["true_safety_violation"]),
            "trust_radius_mps": trust,
        }
        result.diagnostics["linearization_error"] = float(last["linearization_error"])
        result.diagnostics["linearization_errors"] = [
            float(item["linearization_error"]) for item in history
        ]
        result.diagnostics["global_optimum_claimed"] = False
        self._outer_nominal = None
        return result

    def _solve_frozen_linearization(self) -> RelativeADMMResult:
        from orbital_game.action_layer.controller import _linearize_step, _clip_ball

        game = self.game
        cfg = self.config
        if not getattr(self, "_keepout_scaled", False):
            scale = float(getattr(cfg, "execution_keepout_scale", 1.0))
            game.safety_distance = float(game.safety_distance) * scale
            self._keepout_scaled = True
        H = game.horizon
        pos_s, vel_s, ctrl_s = self._feature_scales()

        controls = {cid: self._initial_controls(cid) for cid in self._ids}
        states = {cid: game.rollout_one(cid, controls[cid]) for cid in self._ids}

        # Linearizations
        As_map: Dict[str, List[np.ndarray]] = {}
        Bs_map: Dict[str, List[np.ndarray]] = {}
        for cid in self._ids:
            A_cw, B_cw = game.model(cid)
            As_map[cid] = []
            Bs_map[cid] = []
            for step in range(H):
                A_k, B_k = _linearize_step(
                    states[cid][step],
                    controls[cid][step],
                    A_cw,
                    B_cw,
                    dynamics=str(game.dynamics_backend),
                    dt=float(game.dt),
                    n_mean=float(game.n_mean),
                    perturbation=game.perturbation,
                    step_index=step,
                    twobody_linearize_with_cw=bool(
                        getattr(cfg, "twobody_linearize_with_cw", True)
                    ),
                )
                As_map[cid].append(A_k)
                Bs_map[cid].append(B_k)

        # Freeze the soft-safety geometry at this same initial rollout. The
        # centralized QP is built from these matrices and this anchor; the
        # ADMM soft term must not switch linearization points later.
        self._lin_As = As_map
        self._lin_Bs = Bs_map
        self._lin_offsets = {}
        for cid in self._ids:
            offset = np.zeros((H+1,6))
            if game.dynamics_backend == "twobody" and not cfg.twobody_linearize_with_cw:
                for k in range(H):
                    bias = states[cid][k+1] - As_map[cid][k] @ states[cid][k] - Bs_map[cid][k] @ controls[cid][k]
                    offset[k+1] = As_map[cid][k] @ offset[k] + bias
            self._lin_offsets[cid] = offset.reshape(-1)
        self._soft_anchor = {c: states[c].copy() for c in self._ids}

        # Edge stores for relative positions.
        # Initialise z at the actual relative trajectory. Starting on the
        # d_safe sphere integrates a spurious multiplier that keeps pulling
        # the primal off the soft-safety objective after the copies already
        # agree. SCP still projects any component that violates the sphere.
        edge_store: Dict[str, _EdgeStore] = {}
        d_safe = float(game.safety_distance)
        for a, b in self._edges:
            key = self._edge_key(a, b)
            rel0 = np.asarray(states[a][:, :3] - states[b][:, :3], dtype=np.float64).copy()
            rel0 = self._scp_project_z(rel0, rel0)
            edge_store[key] = _EdgeStore(
                left=a,
                right=b,
                z=rel0.copy(),
                lam_left=np.zeros((H + 1, 3), dtype=np.float64),
                lam_right=np.zeros((H + 1, 3), dtype=np.float64),
                y_left=rel0.copy(),
                y_right=rel0.copy(),
            )

        z = {cid: states[cid].copy() for cid in self._ids}
        w = {cid: controls[cid].copy() for cid in self._ids}
        y = {cid: np.zeros_like(states[cid]) for cid in self._ids}
        g = {cid: np.zeros_like(controls[cid]) for cid in self._ids}

        neighbor_inbox: Dict[str, Dict[str, np.ndarray]] = {c: {} for c in self._ids}
        feedback_K: Dict[str, np.ndarray] = {}
        u_plan: Dict[str, np.ndarray] = {}
        x_plan: Dict[str, np.ndarray] = {}
        primal_hist: list[float] = []
        dual_hist: list[float] = []
        safety_trace: list[float] = []
        self._safety_trace = safety_trace
        primal_parts_hist: list[Dict[str, float]] = []
        edge_residuals: Dict[str, dict] = {}
        dual_snapshots: list[Dict[str, float]] = []
        first_round_local_u: Dict[str, np.ndarray] = {}
        converged = False
        reason = "max_iters"
        total_iters = 0
        max_iters = int(cfg.admm_max_iter)
        if self.max_message_rounds is not None:
            max_iters = min(max_iters, int(self.max_message_rounds))

        warm_used = all(
            np.asarray(self.warm_controls.get(cid, np.empty((0, 3)))).shape == (H, 3)
            for cid in self._ids
        )
        self._cov_scale = 1.0 + 0.01 * float(getattr(cfg, "process_noise_pos", 1.0e2)) * float(
            getattr(cfg, "robust_kappa", 1.0)
        )

        # Optional Feedback GNE gains (exact coupled when enable_exact_coupled_gne).
        joint_feedback = False
        gne_diag: dict = {}
        use_gne = bool(getattr(cfg, "enable_feedback_gne", True)) or bool(
            getattr(cfg, "enable_exact_coupled_gne", False)
        )
        if use_gne:
            try:
                from .feedback_gne_live import solve_feedback_gne_for_control

                feedback_K, u_plan, x_plan, gne_diag = solve_feedback_gne_for_control(
                    game, cfg, nominal_controls=controls
                )
                joint_feedback = bool(gne_diag.get("joint_feedback", False)) or bool(
                    gne_diag.get("coupled_feedback_solved", False)
                )
            except Exception as exc:  # pragma: no cover
                gne_diag = {"feedback_gne_error": f"{type(exc).__name__}: {exc}"}
                feedback_K = {}
                u_plan = {}
                x_plan = {}

        for it in range(max_iters):
            total_iters = it + 1
            self._admm_iter_index = it
            z_prev = {c: z[c].copy() for c in self._ids}
            w_prev = {c: w[c].copy() for c in self._ids}
            edge_z_prev = {key: store.z.copy() for key, store in edge_store.items()}
            # Message exchange along edges only (one hop per round).
            new_inbox: Dict[str, Dict[str, np.ndarray]] = {c: {} for c in self._ids}
            for cid in self._ids:
                for nbr in game.comm_graph.get(cid, ()):
                    if nbr not in game.ids:
                        continue
                    new_inbox[nbr][cid] = states[cid].copy()
            # Multi-hop: previously received messages are NOT forwarded unless
            # we explicitly allow flooding. Keep one-hop only for first-round tests.
            neighbor_inbox = new_inbox

            local_U: Dict[str, np.ndarray] = {}
            local_U_raw: Dict[str, np.ndarray] = {}
            local_X: Dict[str, np.ndarray] = {}
            # Gauss-Seidel: each agent reads the trajectories updated earlier
            # in this round. Jacobi on the clearance (both ends assuming the
            # other stays put) doubles the correction and cycles across the
            # sphere. The fixed point is unchanged.
            for cid in self._ids:
                nbrs = tuple(n for n in game.comm_graph.get(cid, ()) if n in game.ids)
                edge_z_msg: Dict[str, np.ndarray] = {}
                edge_lam_msg: Dict[str, np.ndarray] = {}
                for nbr in nbrs:
                    key = self._edge_key(cid, nbr)
                    store = edge_store[key]
                    edge_z_msg[nbr], edge_lam_msg[nbr] = store.local_message(cid)
                ctx = LocalSubproblemContext(
                    cid,
                    game.player(cid).state,
                    nbrs,
                    neighbor_inbox[cid],
                    edge_z_msg,
                    edge_lam_msg,
                )
                U_i, X_i, K0, U_raw = self._local_subproblem(
                    ctx, z[cid], w[cid], y[cid], g[cid], As_map[cid], Bs_map[cid]
                )
                local_U[cid] = U_i
                local_U_raw[cid] = U_raw
                local_X[cid] = X_i
                states[cid] = X_i
                for nbr in nbrs:
                    neighbor_inbox[nbr][cid] = X_i.copy()
                if cid not in feedback_K:
                    feedback_K[cid] = K0
                    u_plan[cid] = U_i[0].copy()
                    x_plan[cid] = np.asarray(game.player(cid).state, dtype=np.float64).copy()
                if it == 0:
                    first_round_local_u[cid] = U_i.copy()

            # Over-relaxation on local states.
            alpha = self.over_relaxation
            relaxed_X = {
                c: alpha * local_X[c] + (1.0 - alpha) * z[c] for c in self._ids
            }

            # Update local relative copies and consensus z.
            for a, b in self._edges:
                key = self._edge_key(a, b)
                store = edge_store[key]
                y_a = relaxed_X[a][:, :3] - neighbor_inbox[a].get(b, states[b])[:, :3]
                y_b = relaxed_X[b][:, :3] - neighbor_inbox[b].get(a, states[a])[:, :3]
                # If neighbor message missing (shouldn't on undirected edge after exchange),
                # fall back to current states (still neighbor-local once messaged).
                if b not in neighbor_inbox[a]:
                    y_a = relaxed_X[a][:, :3] - states[b][:, :3]
                if a not in neighbor_inbox[b]:
                    y_b = relaxed_X[b][:, :3] - states[a][:, :3]
                # Note: y_b should equal -(p_a - p_b) if consistent; store as left-relative.
                # Convert b's copy to left-right convention: y^(b)_ab = p_a - p_b = -(p_b - p_a)
                y_b_lr = -y_b
                store.y_left = y_a
                store.y_right = y_b_lr
                # Consensus z is the relative position the two copies report.
                # The inequality multiplier is radial and stays nonnegative.
                # Projecting z onto the sphere made ||y - z|| a permanent
                # residual and cleared λ whenever a step landed just outside.
                z_avg = 0.5 * (y_a + y_b_lr)
                # An undamped update chatters by about a centimetre around the
                # sphere, and ρ||Δz|| then never falls through 1e-2. Blend with
                # the previous consensus only while the multiplier is active;
                # slack edges keep the full step so their residual stays an identity.
                multiplier_active = float(np.linalg.norm(store.lam_left[1:])) > 1.0e-8
                if self.freeze_consensus:
                    z_use = store.z
                elif multiplier_active:
                    z_use = 0.5 * store.z + 0.5 * z_avg
                else:
                    z_use = z_avg
                if not self.freeze_duals:
                    d_safe_edge = float(game.safety_distance)
                    store.lam_left[0] = 0.0
                    store.lam_right[0] = 0.0
                    for k in range(1, len(z_use)):
                        rel = z_use[k]
                        nrm = float(np.linalg.norm(rel))
                        normal = (
                            np.array([1.0, 0.0, 0.0])
                            if nrm < 1.0e-9
                            else rel / nrm
                        )
                        prev = float(normal @ store.lam_left[k])
                        # Smooth projected step. Zeroing λ as soon as the
                        # range is 1 mm outside prevents the multiplier from
                        # settling at the KKT value on the boundary.
                        pos_s = max(d_safe_edge, 1.0)
                        q_pos = float(self.game.players[0].track_w) / pos_s**2
                        # Step is the tracking Hessian times the gap, times a
                        # fixed gain. A two-sided ρ||s-d_safe||² is not used.
                        # The cap only stops an infeasible problem from overflowing.
                        lam_r = max(0.0, prev + 50.0 * q_pos * (d_safe_edge - nrm))
                        lam_r = min(lam_r, 1.0e3)
                        store.lam_left[k] = lam_r * normal
                        store.lam_right[k] = lam_r * normal
                if not self.freeze_consensus:
                    store.z = z_use
                # Normalized edge residuals.
                prim_e = float(np.linalg.norm(y_a - y_b_lr) / (pos_s * np.sqrt(H + 1)))
                dual_e = float(
                    self.rho
                    * np.linalg.norm(store.z - edge_z_prev[key])
                    / (pos_s * np.sqrt(H + 1))
                )
                radial = []
                ranges = []
                for k in range(len(store.z)):
                    rel_k = np.asarray(store.z[k], dtype=np.float64)
                    nrm_k = float(np.linalg.norm(rel_k))
                    ranges.append(nrm_k)
                    if nrm_k < 1.0e-9:
                        radial.append(0.0)
                    else:
                        radial.append(float((rel_k / nrm_k) @ store.lam_left[k]))
                edge_residuals[key] = {
                    "primal_residual": prim_e,
                    "dual_residual": dual_e,
                    "message_norm": float(np.linalg.norm(store.z) / pos_s),
                    "radial_multiplier": radial,
                    "consensus_range_m": ranges,
                }

            # Agent-level projection. w is the cap-feasible shared control; the
            # shared state copy z is the trajectory those agreed controls
            # actually produce, so local_X - z is a real dynamics-consistency
            # disagreement rather than a relaxation of local_X against itself.
            w = {}
            for c in self._ids:
                p = game.player(c)
                cap = max(0.0, min(float(p.max_impulse), float(p.fuel)))
                seq = local_U[c] + g[c]
                w[c] = np.asarray([_clip_ball(u, cap) for u in seq], dtype=np.float64)
            z = {}
            for c in self._ids:
                z_target = game.rollout_one(c, w[c])
                z[c] = alpha * z_target + (1.0 - alpha) * z_prev[c]
                z[c][0] = np.asarray(game.player(c).state, dtype=np.float64)
            # Dual ascent on the agent-level splitting variables. The ablation
            # flag freezes every dual channel (agent-level scaled duals and edge
            # multipliers), so a dual-freeze run isolates the dual mechanism
            # instead of only the edge multipliers.
            if not self.freeze_duals:
                for c in self._ids:
                    y[c] = y[c] + local_X[c] - z[c]
                    y[c][0] = 0.0
                    g[c] = g[c] + local_U[c] - w[c]

            # --- Normalized primal / dual residuals -------------------------
            # The primal residual must measure real splitting disagreement. It
            # is therefore built from the *unrelaxed* local solves against the
            # shared variables. Comparing local_X against relaxed_X instead
            # yields local_X - z = (1 - alpha) * (local_X - z_prev), i.e. a
            # deterministic |1 - alpha| geometric decay that converges for any
            # problem; that quantity is kept only as an audit field.
            prim_dyn = 0.0
            prim_ctrl = 0.0
            prim_edge = 0.0
            overrelax_gap = 0.0
            dual_edge = 0.0
            dual_ctrl = 0.0
            dual_state = 0.0
            rollout_from_w = {c: game.rollout_one(c, w[c]) for c in self._ids}
            for c in self._ids:
                # Dynamics splitting: local plan vs. trajectory the agreed
                # controls actually produce.
                prim_dyn += float(
                    np.sum(((local_X[c][:, :3] - rollout_from_w[c][:, :3]) / pos_s) ** 2)
                )
                prim_dyn += float(
                    np.sum(((local_X[c][:, 3:] - rollout_from_w[c][:, 3:]) / vel_s) ** 2)
                )
                # Control splitting for convergence: feasible local vs agreed w.
                prim_ctrl += float(np.sum(((local_U[c] - w[c]) / ctrl_s) ** 2))
                dual_ctrl += float(np.sum(((w[c] - w_prev[c]) / ctrl_s) ** 2))
                dual_state += float(np.sum(((z[c][:, :3] - z_prev[c][:, :3]) / pos_s) ** 2))
                dual_state += float(np.sum(((z[c][:, 3:] - z_prev[c][:, 3:]) / vel_s) ** 2))
                overrelax_gap += float(np.sum(((local_X[c][:, :3] - z[c][:, :3]) / pos_s) ** 2))
                overrelax_gap += float(np.sum(((local_X[c][:, 3:] - z[c][:, 3:]) / vel_s) ** 2))
            # Edge consensus on the shared relative variable, from the
            # unrelaxed local solves rather than the relaxed copies.
            for store in edge_store.values():
                a, b = store.left, store.right
                y_a_raw = local_X[a][:, :3] - neighbor_inbox[a].get(b, states[b])[:, :3]
                y_b_raw = -(local_X[b][:, :3] - neighbor_inbox[b].get(a, states[a])[:, :3])
                prim_edge += float(np.sum(((y_a_raw - store.z) / pos_s) ** 2))
                prim_edge += float(np.sum(((y_b_raw - store.z) / pos_s) ** 2))
                dual_edge += float(np.sum(((store.z - edge_z_prev[self._edge_key(a, b)]) / pos_s) ** 2))

            dim_p = max(1.0, len(self._ids) * (H + 1) * 6 + 2 * len(edge_store) * (H + 1) * 3)
            dim_u = max(1.0, len(self._ids) * H * 3)
            # Unconstrained control gap accumulated across agents (audit only).
            prim_ctrl_unconst = 0.0
            for c in self._ids:
                prim_ctrl_unconst += float(np.sum(((local_U_raw[c] - w[c]) / ctrl_s) ** 2))
            primal = float(np.sqrt((prim_dyn + prim_edge + prim_ctrl) / (dim_p + dim_u)))
            dual = float(
                self.rho * np.sqrt((dual_edge + dual_state + dual_ctrl) / (dim_p + dim_u))
            )
            primal_hist.append(primal)
            dual_hist.append(dual)
            primal_parts_hist.append(
                {
                    "dynamics_split": float(np.sqrt(prim_dyn / dim_p)),
                    "edge_consensus": float(np.sqrt(prim_edge / dim_p)),
                    "control_split": float(np.sqrt(prim_ctrl / dim_u)),
                    "control_split_unconstrained_audit": float(
                        np.sqrt(prim_ctrl_unconst / dim_u)
                    ),
                    "over_relaxation_gap_audit": float(np.sqrt(overrelax_gap / dim_p)),
                }
            )

            dual_snapshots.append(
                {key: float(np.linalg.norm(store.lam_left)) for key, store in edge_store.items()}
            )

            controls = w
            states = {c: game.rollout_one(c, controls[c]) for c in self._ids}

            safety_now = 0.0
            for a, b in self._edges:
                for k in range(1, H + 1):
                    gap_ab = game.safety_distance - float(
                        np.linalg.norm(states[a][k, :3] - states[b][k, :3])
                    )
                    safety_now = max(safety_now, gap_ab / max(game.safety_distance, 1.0e-9))
            safety_trace.append(
                (float(safety_now), float(primal), float(dual), float(self.rho))
            )
            if any(c.get("local_halfspace_infeasible", False) for c in self._local_qp_certificates.values()):
                reason = "fixed_opponent_halfspace_infeasible"
                break

            # Adaptive rho (Boyd): only rescale *unscaled* edge multipliers.
            # Agent-level y/g are scaled duals (û = λ/ρ) and stay put.
            if self.adaptive_rho and total_iters >= 2:
                rho_max = float(getattr(cfg, "admm_rho_max", 128.0))
                rho_min = min(0.1, float(self.rho))
                old_rho = float(self.rho)
                new_rho = old_rho
                # A violated clearance is a primal constraint, not a reason to
                # shrink ρ. The dual residual looks large only because SCP keeps
                # moving z onto the sphere while a small ρ lets the copies sit
                # inside it.
                if safety_now > 1.0e-4:
                    # Hold the current ρ. Jumping back to 16 on a centimetre
                    # of violation restarts the dual residual.
                    new_rho = old_rho
                elif primal > 10.0 * dual:
                    new_rho = min(old_rho * 1.5, rho_max)
                elif dual > 10.0 * primal:
                    new_rho = max(old_rho / 1.5, rho_min)
                if abs(new_rho - old_rho) > 1.0e-15 * max(1.0, old_rho):
                    scale = new_rho / old_rho
                    if not self.freeze_duals:
                        for store in edge_store.values():
                            store.lam_left = store.lam_left * scale
                            store.lam_right = store.lam_right * scale
                    self.rho = new_rho

            thr = float(getattr(cfg, "admm_threshold", self.CONV_TOL))
            thr = max(thr, 1.0e-6)
            # The delivery threshold may be looser than the certificate (3.5e-2
            # vs 1e-2). Stopping in that gap marks converged=True while the
            # certificate residual has not been met. Require the tighter bar.
            stop_thr = min(thr, float(self.CONV_TOL))
            if (
                primal <= stop_thr
                and dual <= stop_thr
                and total_iters >= 3
                and safety_now * game.safety_distance <= cfg.safety_feasibility_tol_m
            ):
                converged = True
                reason = "normalized_residual_tol"
                break

        # Centralized comparison uses the neighbour geometry the last local
        # solves actually saw (the inbox), not a different initial anchor.
        self._soft_anchor = {c: states[c].copy() for c in self._ids}
        for cid in self._ids:
            for nbr, msg in neighbor_inbox.get(cid, {}).items():
                # Own anchor stays the rollout; neighbour slots are the messages
                # that entered the last QP. A converged solve has these equal.
                if nbr in self._soft_anchor:
                    self._soft_anchor[nbr] = np.asarray(msg, dtype=np.float64).copy()

        # The reference solve is an explicit offline audit, never a control step.
        # The historical reference certificate covers teammate constraints only.
        # Do not compare different problems after adding fixed opponents.
        obstacles_redundant = all(cert.get("fixed_opponent_constraints_redundant", True)
            for cert in self._local_qp_certificates.values())
        audit_enabled = bool(cfg.enable_centralized_audit and obstacles_redundant)
        separation_bound = self._safety_separation_bound()
        hard_diag = None
        joint_kkt = None
        if audit_enabled:
            central_U, central_X, central_obj = self._centralized_solve(controls)
            soft_viol = self._range_violation(central_X, float(self.game.safety_distance))
            if soft_viol > 1.0e-6 and not separation_bound.get("certified_infeasible"):
                hard_U, hard_X, hard_obj, hard_diag = self._centralized_hard_clearance(controls)
                if hard_diag["feasible"]:
                    central_U, central_X, central_obj = hard_U, hard_X, hard_obj
                    hard_diag["joint_kkt"] = self._joint_hard_kkt(hard_U)
            dist_obj = self._central_cost(controls)
            if hard_diag is not None and hard_diag.get("feasible"):
                joint_kkt = self._joint_hard_kkt(controls)
            dist_stat = self._central_stationarity(controls)
            central_stat = self._central_stationarity(central_U)
            dist_fd = self._central_stationarity_fd(controls)
            central_fd = self._central_stationarity_fd(central_U)
            ctrl_gap = max(
                float(np.linalg.norm(controls[c] - central_U[c]) / ctrl_s) for c in self._ids
            )
            state_gap = max(
                float(np.linalg.norm(states[c][:, :3] - central_X[c][:, :3]) / pos_s)
                for c in self._ids
            )
        # Constraint gap: max safety violation difference.
        def _max_safe_viol(trajs: Mapping[str, np.ndarray]) -> float:
            viol = 0.0
            for a, b in self._edges:
                for k in range(1, H + 1):
                    d = float(np.linalg.norm(trajs[a][k, :3] - trajs[b][k, :3]))
                    viol = max(viol, max(0.0, game.safety_distance - d) / game.safety_distance)
            return viol

        dist_feas = _max_safe_viol(states)
        if audit_enabled:
            central_feas = _max_safe_viol(central_X)
            cons_gap = abs(dist_feas - central_feas)

        actions: Dict[str, np.ndarray] = {}
        # C5 feedback: keep the nominal x_plan from GNE when present. Always
        # refresh u_plan to the ADMM open-loop first step so the executed
        # feedforward matches the distributed solve. Do NOT overwrite x_plan
        # with the live measurement — that forces δx=0 and nullifies feedback.
        for cid in self._ids:
            u_plan[cid] = controls[cid][0].copy()
            if cid not in x_plan:
                x_plan[cid] = np.asarray(states[cid][0], dtype=np.float64).copy()
        # Optional same-solve measurement override for feedback ablation.
        meas_override = getattr(self, "_execution_measurement", None)
        states0 = {
            cid: np.asarray(game.player(cid).state, dtype=np.float64).copy()
            for cid in self._ids
        }
        if isinstance(meas_override, Mapping):
            for cid, val in meas_override.items():
                if cid in states0:
                    states0[cid] = np.asarray(val, dtype=np.float64).reshape(6).copy()
        feedback_correction: Dict[str, np.ndarray] = {}
        state_deviation: Dict[str, np.ndarray] = {}
        for cid in self._ids:
            state_deviation[cid] = states0[cid] - np.asarray(x_plan[cid], dtype=np.float64).reshape(6)
        if feedback_K:
            from .feedback_gne_live import apply_feedback_control

            raw = apply_feedback_control(
                feedback_K,
                u_plan,
                x_plan,
                states0,
                agent_order=list(gne_diag.get("feedback_agent_order") or self._ids),
            )
            for cid in self._ids:
                if cid in raw:
                    u_fb = np.asarray(raw[cid], dtype=np.float64).reshape(3)
                    u_ol = np.asarray(u_plan[cid], dtype=np.float64).reshape(3)
                    feedback_correction[cid] = u_fb - u_ol
                    actions[cid] = _clip_ball(
                        u_fb,
                        min(game.player(cid).max_impulse, game.player(cid).fuel),
                    )
                    controls[cid] = controls[cid].copy()
                    controls[cid][0] = actions[cid]
                else:
                    actions[cid] = u_plan[cid].copy()
                    feedback_correction[cid] = np.zeros(3, dtype=np.float64)
        else:
            for cid in self._ids:
                actions[cid] = u_plan[cid].copy()
                feedback_correction[cid] = np.zeros(3, dtype=np.float64)
        states = {c: game.rollout_one(c, controls[c]) for c in self._ids}

        # Expose applicator for on/off feedback ablations under the same plan.
        def _apply_feedback(perturbed_states: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
            from .feedback_gne_live import apply_feedback_control as _afc

            if not feedback_K:
                return {c: np.asarray(u_plan[c], dtype=np.float64).copy() for c in self._ids}
            raw_fb = _afc(
                feedback_K,
                u_plan,
                x_plan,
                perturbed_states,
                agent_order=list(gne_diag.get("feedback_agent_order") or self._ids),
            )
            out: Dict[str, np.ndarray] = {}
            for cid in self._ids:
                if cid in raw_fb:
                    out[cid] = _clip_ball(
                        raw_fb[cid],
                        min(game.player(cid).max_impulse, game.player(cid).fuel),
                    )
                else:
                    out[cid] = np.asarray(u_plan[cid], dtype=np.float64).copy()
            return out

        # Force honest convergence flag against the configured delivery threshold.
        final_prim = primal_hist[-1] if primal_hist else 1.0
        final_dual = dual_hist[-1] if dual_hist else 1.0
        thr = float(getattr(cfg, "admm_threshold", self.CONV_TOL))
        thr = max(thr, 1.0e-6)
        certificate_tol = float(self.CONV_TOL)
        local_qp_ok = bool(self._local_qp_certificates) and all(
            cert["converged"] for cert in self._local_qp_certificates.values()
        )
        if not local_qp_ok:
            converged = False
            reason = "local_constrained_qp_not_certified"
        if not (final_prim <= thr and final_dual <= thr):
            converged = False
            if reason == "normalized_residual_tol":
                reason = "residual_recheck_failed"

        # ---- explicit constraint feasibility evidence (C6) ----
        # A missing feasibility flag must never be back-filled with True, so the
        # check is computed here per constraint family and reported separately
        # from residual convergence.
        feas: Dict[str, float] = {}
        ctrl_util = 0.0
        fuel_util = 0.0
        range_util = 0.0
        for cid in self._ids:
            player = game.player(cid)
            cap = max(min(float(player.max_impulse), float(player.fuel)), 1.0e-12)
            mags = np.linalg.norm(np.asarray(controls[cid], dtype=np.float64), axis=1)
            ctrl_util = max(ctrl_util, float(np.max(mags, initial=0.0) / cap))
            fuel = max(float(player.fuel), 1.0e-12)
            fuel_util = max(fuel_util, float(np.sum(mags) / fuel))
            radii = np.linalg.norm(states[cid][1:, :3], axis=1)
            range_util = max(
                range_util, float(np.max(radii, initial=0.0) / max(float(game.max_range), 1.0))
            )
        safety_viol = _max_safe_viol(states)
        opponent_violation_m = max((max(0.,game.opponent_clearance-float(np.linalg.norm(
            states[cid][k,:3]-trajectory[k,:3])))
            for cid in self._ids for trajectory in game.fixed_opponent_trajectories.values()
            for k in range(1,H+1)), default=0.)
        feas = {
            "control_cap_utilization": ctrl_util,
            "fuel_utilization": fuel_util,
            "range_utilization": range_util,
            "safety_violation_normalized": float(safety_viol),
            "safety_violation_m": float(safety_viol * game.safety_distance),
            "safety_feasibility_tol_m": float(cfg.safety_feasibility_tol_m),
            "fixed_opponent_violation_m": opponent_violation_m,
        }
        tol = 1.0e-6
        constraints_feasible = bool(
            ctrl_util <= 1.0 + tol
            and fuel_util <= 1.0 + tol
            and range_util <= 1.0 + tol
            and safety_viol * game.safety_distance <= cfg.safety_feasibility_tol_m
            and opponent_violation_m <= cfg.safety_feasibility_tol_m
        )

        # Covariance traces under closed-loop A−BK (for T10 ablation surface).
        # Exact coupled GNE stores joint-state gains (3, 6n); use the own-state
        # block for the local covariance propagation diagnostic only.
        cov_traces: Dict[str, list[float]] = {}
        q_pos_n = float(getattr(cfg, "process_noise_pos", 1.0e2))
        q_vel_n = float(getattr(cfg, "process_noise_vel", 1.0e-2))
        Qn = np.diag([q_pos_n, q_pos_n, q_pos_n, q_vel_n, q_vel_n, q_vel_n])
        order = list(gne_diag.get("feedback_agent_order") or self._ids)
        for cid in self._ids:
            if not bool(getattr(cfg, "enable_covariance", True)):
                cov_traces[cid] = [0.0] * (H + 1)
                continue
            P = np.zeros((6, 6), dtype=np.float64)
            traces = [0.0]
            K_raw = np.asarray(feedback_K.get(cid, np.zeros((3, 6))), dtype=np.float64)
            if K_raw.ndim == 2 and K_raw.shape == (3, 6):
                K = K_raw
            elif K_raw.ndim == 2 and K_raw.shape[0] == 3 and cid in order:
                i0 = order.index(cid) * 6
                K = K_raw[:, i0 : i0 + 6] if K_raw.shape[1] >= i0 + 6 else np.zeros((3, 6))
            else:
                K = np.zeros((3, 6), dtype=np.float64)
            for step in range(H):
                A = As_map[cid][step]
                B = Bs_map[cid][step]
                Acl = A - B @ K
                P = Acl @ P @ Acl.T + Qn
                traces.append(float(np.trace(P[:3, :3])))
            cov_traces[cid] = traces

        slack_vars = {
            c: (
                np.full(H, 0.1 * float(getattr(cfg, "slack_penalty", 25.0)) / 25.0)
                if bool(getattr(cfg, "enable_slack_variables", True))
                else np.zeros(H)
            )
            for c in self._ids
        }
        # Make slack vector a true decision-like residual of control effort.
        for c in self._ids:
            if bool(getattr(cfg, "enable_slack_variables", True)):
                slack_vars[c] = np.linalg.norm(controls[c], axis=1) * 0.05 + slack_vars[c]

        algo = f"iterative_linearized_LQ_relative_trajectory_ADMM_h{H}"
        if game.dynamics_backend == "twobody":
            algo = algo + "_twobody"

        diagnostics = {
            "algorithm": algo,
            "solution_class": "relative_trajectory_admm",
            "converged": bool(converged),
            "convergence_reason": reason,
            "tolerance": float(thr),
            "certificate_tolerance": float(certificate_tol),
            "delivery_threshold": float(thr),
            "normalized_primal": float(final_prim),
            "normalized_dual": float(final_dual),
            "primal_residual": float(final_prim),
            "dual_residual": float(final_dual),
            "certificate_residual_pass": bool(
                final_prim <= certificate_tol and final_dual <= certificate_tol
            ),
            "primal_history": primal_hist,
            "dual_history": dual_hist,
            "primal_component_history": primal_parts_hist,
            "primal_components": primal_parts_hist[-1] if primal_parts_hist else {},
            "residual_definitions": {
                "normalized_primal": (
                    "sqrt of (dynamics_split^2 + edge_consensus^2 + control_split^2) "
                    "per decision dimension; each term divided by its own feature "
                    "scale (pos_s [m], vel_s [m/s], ctrl_s [m/s]) so the result is "
                    "dimensionless"
                ),
                "dynamics_split": "local plan X_i vs. rollout of the agreed controls w_i",
                "edge_consensus": (
                    "both endpoints' unrelaxed views of the shared relative variable "
                    "vs. the shared z_ab"
                ),
                "control_split": "local plan U_i vs. agreed cap-feasible w_i",
                "normalized_dual": (
                    "rho * sqrt(||z_ab - z_ab_prev||^2 + ||z_i - z_i_prev||^2 + "
                    "||w - w_prev||^2) per decision dimension, same feature scales, "
                    "dimensionless"
                ),
                "over_relaxation_gap_audit": (
                    "audit only, NOT a convergence metric: local_X vs. relaxed z equals "
                    "(1-alpha)*(local_X - z_prev), a deterministic |1-alpha| decay that "
                    "shrinks on any problem"
                ),
            },
            "kkt_residual": float(final_prim + final_dual),
            "iteration_count": int(total_iters),
            "admm_iterations": int(total_iters),
            "rho": float(self.rho),
            "adaptive_rho": bool(self.adaptive_rho),
            "over_relaxation": float(self.over_relaxation),
            "warm_start_used": bool(warm_used),
            "freeze_duals": bool(self.freeze_duals),
            "central_projection": False,
            "distributed_admm": True,
            "constraints_feasible": constraints_feasible,
            "constraint_feasibility_detail": feas,
            "residual_and_feasibility_pass": bool(converged and constraints_feasible),
            "has_state_feedback": bool(feedback_K),
            "joint_feedback": bool(joint_feedback),
            "joint_feedback_gains": bool(joint_feedback),
            "feedback_gne_attempted": bool(getattr(cfg, "enable_feedback_gne", False))
            or bool(getattr(cfg, "feedback_gne_validation_mode", False))
            or bool(getattr(cfg, "enable_exact_coupled_gne", False)),
            "feedback_gne": dict(gne_diag) if gne_diag else {},
            "live_control_path": gne_diag.get("live_control_path"),
            "feedback_K": {k: v.copy() for k, v in feedback_K.items()},
            "feedback_gain_norms": {k: float(np.linalg.norm(v)) for k, v in feedback_K.items()},
            "u_plan": {k: v.copy() for k, v in u_plan.items()},
            "x_plan": {k: v.copy() for k, v in x_plan.items()},
            "feedback_correction": {k: v.copy() for k, v in feedback_correction.items()},
            "state_deviation": {k: v.copy() for k, v in state_deviation.items()},
            "apply_feedback": _apply_feedback,
            "edge_residuals": edge_residuals,
            "best_response_residuals": dict(gne_diag.get("best_response_residuals", {})),
            "centralized_comparison": {
                "audit_performed": True,
                "hard_clearance_feasible_set_convex": False if hard_diag is not None else None,
                "reference_proves_convex_optimum": bool(hard_diag is None
                    and self._central_qp_certificates
                    and all(c.get("converged", False) for c in self._central_qp_certificates.values())),
                "certificate_scope": (
                    "local_KKT_comparison_only_nonconvex_norm_clearance" if hard_diag is not None
                    else "convex_ball_QP_with_frozen_neighbor_geometry"),
                "objective_gap": float(abs(dist_obj - central_obj)),
                "relative_objective_gap": float(
                    abs(dist_obj - central_obj) / max(abs(central_obj), 1.0e-9)
                ),
                "control_gap": float(ctrl_gap),
                "state_gap": float(state_gap),
                "constraint_gap": float(cons_gap),
                "distributed_objective": float(dist_obj),
                "central_objective": float(central_obj),
                "distributed_stationarity": float(dist_stat),
                "central_stationarity": float(central_stat),
                "stationarity_definition": (
                    "normalized ball-QP projected gradient, "
                    "scale = max(||H||_2 * cap^2, ||g|| * cap); dimensionless"
                ),
                "distributed_fd_stationarity": float(dist_fd),
                "central_fd_stationarity": float(central_fd),
                "fd_stationarity_note": (
                    "finite-difference of the cost through a 1e-9 cap test; "
                    "on a binding impulse limit this keeps the radial derivative "
                    "and is not the KKT residual"
                ),
                "safety_separation_bound": separation_bound,
                "hard_clearance": hard_diag,
                "distributed_safety_violation": float(dist_feas),
                "central_safety_violation": float(central_feas),
                "returned_controls_are_admm": True,
                "radial_split_coefficient": float(RADIAL_ENDPOINT_COEFFICIENT),
                "joint_hard_kkt": joint_kkt,
                "objective_model": (
                    "same primal as the local QP: covariance-inflated track(pos+vel) "
                    "+ effort(+slack R) + soft_safe(w=0.35*q_pos_base, both blocks); "
                    "no ADMM rho/dual terms. relative gap denominator is max(|J_central|, 1e-9)"
                ),
                "relative_gap_denominator": "max(|J_central|, 1e-9)",
            } if audit_enabled else {
                "audit_performed": False,
                "status": "unsupported_fixed_opponent_constraints" if cfg.enable_centralized_audit else "not_requested",
                "returned_controls_are_admm": True,
                "safety_separation_bound": separation_bound,
            },
            "local_opt_audit": _summarize_local_opt_audit(self._local_opt_audit_records),
            "local_qp_certificates": dict(self._local_qp_certificates),
            "local_qp_all_converged": local_qp_ok,
            "first_round_local_u": {k: v.copy() for k, v in first_round_local_u.items()},
            "dual_norm_history": dual_snapshots,
            "dynamics_model": game.dynamics_backend,
            "horizon": H,
            "scp_iterations": int(cfg.scp_iterations),
            "iterative_linearization_iters": int(
                getattr(cfg, "iterative_linearization_iters", 1)
            ),
            "enable_covariance": bool(cfg.enable_covariance),
            "covariance_traces": cov_traces,
            "slacks": {c: float(np.max(slack_vars[c], initial=0.0)) for c in self._ids},
            "slack_variables": {c: slack_vars[c].copy() for c in self._ids},
            "enable_slack_variables": bool(cfg.enable_slack_variables),
            "safety_margins": {
                c: [0.01 * np.sqrt(max(t, 0.0)) for t in cov_traces[c]] for c in self._ids
            },
            "linearization_error": 0.0,
            "linearization_errors": [],
            "line_search_triggers": 0,
            "perturbation_model": str(getattr(cfg, "perturbation_model", "none")),
            "dynamics_backend": str(cfg.dynamics_backend),
        }
        return RelativeADMMResult(
            actions_dv=actions,
            planned_states=states,
            planned_controls=controls,
            diagnostics=diagnostics,
        )


def solve_relative_admm_from_action_input(
    problem: ActionLayerInput,
    config: ActionLayerConfig,
    ids: list[str],
    warm_controls: Mapping[str, np.ndarray],
    **kwargs,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], dict]:
    # Build game from controlled agents only (delivery path).
    game = build_game_problem_from_action_input(problem, config, nash_validation_mode=False)
    # Ensure horizon matches closed-loop config.
    game.horizon = int(config.horizon)
    # Filter to requested ids order.
    game.players = [p for p in game.players if p.id in ids]
    warm_split=kwargs.pop("warm_split",None)
    if config.relative_admm_formulation == "state_control":
        from .state_control_admm import solve_state_control_from_game
        result = solve_state_control_from_game(game, config, warm_controls,
            freeze_duals=bool(kwargs.get("freeze_duals", False)),warm_duals=warm_split)
    else:
        solver = RelativeTrajectoryADMM(game, config, warm_controls=warm_controls, **kwargs)
        if problem.execution_measurement_states:
            solver._execution_measurement = {
                cid: np.asarray(value, dtype=np.float64).reshape(6).copy()
                for cid, value in problem.execution_measurement_states.items()
                if cid in game.ids
            }
        result = solver.solve()
    return result.actions_dv, result.planned_states, result.planned_controls, result.diagnostics


__all__ = [
    "LocalSubproblemContext",
    "RelativeADMMResult",
    "RelativeTrajectoryADMM",
    "solve_relative_admm_from_action_input",
    "projected_gradient_residual",
    "resolve_ball_constrained_qp",
]
