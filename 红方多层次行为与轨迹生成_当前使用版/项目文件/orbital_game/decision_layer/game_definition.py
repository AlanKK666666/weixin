"""B1 unified differential-game definition (contract decision layer).

Intercept / pursuit-evasion / encirclement are parameterizations of the same
``GameDefinition``, not unrelated heuristics.

State (LVLH relative): x = [p; v] ∈ R^6
Dynamics (default two-body execution map): x_{k+1}=f_P35(x_k, Δv_k)
Observation: y = C x (default full state) with optional delay/drop.
Discrete intent i ∈ {intercept, pursuit, encircle, hold}
Continuous control Δv ∈ R^3, ‖Δv‖ ≤ u_max (impulse at step start)
Payoff (player p): J_p = Σ_k L_p(x_k, u_k, i_k) + Ψ_p(x_T)
Terminal: capture ‖p_rel‖ ≤ r_cap, escape t≥T, or encircle ring+gap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np

ScenarioKind = Literal["intercept", "pursuit", "encircle"]
PlayerRole = Literal["pursuer", "evader", "blocker", "neutral"]


@dataclass
class PlayerSpec:
    player_id: str
    role: PlayerRole
    team: str = "red"
    u_max: float = 5.0


@dataclass
class GameDefinition:
    """Unified game container used by decision + action layers."""

    scenario: ScenarioKind
    players: List[PlayerSpec]
    dt: float = 10.0
    horizon: int = 12
    mean_motion: float = 0.001108
    mu_earth: float = 3.986004418e14
    dynamics_backend: str = "twobody"
    state_dimension: int = 6
    action_dimension: int = 3
    action_semantics: str = "impulse_delta_v_at_step_start"
    capture_radius_m: float = 400.0
    encircle_radius_m: float = 800.0
    max_escape_gap_deg: float = 90.0
    # Stage weights for intercept MIP-DP (approach / blockade / terminal).
    stage_weights: Tuple[float, float, float] = (1.0, 1.2, 1.5)
    lyapunov_kp: float = 2.0e-4
    lyapunov_kd: float = 4.0e-3
    hji_u_max: float = 0.5
    hji_evader_u_max: float = 0.45
    fuel_quota: Mapping[str, float] = field(default_factory=dict)
    target_priority: Mapping[str, float] = field(default_factory=dict)
    notes: str = ""

    def continuous_A_B(self) -> Tuple[np.ndarray, np.ndarray]:
        """CW continuous-time linearization about circular reference."""
        n = float(self.mean_motion)
        A = np.zeros((6, 6), dtype=np.float64)
        A[0, 3] = 1.0
        A[1, 4] = 1.0
        A[2, 5] = 1.0
        A[3, 0] = 3.0 * n * n
        A[3, 4] = 2.0 * n
        A[4, 3] = -2.0 * n
        A[5, 2] = -(n * n)
        B = np.zeros((6, 3), dtype=np.float64)
        B[3:, :] = np.eye(3)
        return A, B

    def discrete_A_B(self) -> Tuple[np.ndarray, np.ndarray]:
        """Simple Euler discretisation of CW (matches env-scale demos)."""
        Ac, Bc = self.continuous_A_B()
        dt = float(self.dt)
        A = np.eye(6) + Ac * dt
        B = Bc * dt
        return A, B

    def validate_state_action(
        self, state: np.ndarray, action: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Validate and normalize the common six-state/three-action interface."""
        x = np.asarray(state, dtype=np.float64)
        u = np.asarray(action, dtype=np.float64)
        if x.shape != (self.state_dimension,) or not np.all(np.isfinite(x)):
            raise ValueError("game state must be a finite six-dimensional vector")
        if u.shape != (self.action_dimension,) or not np.all(np.isfinite(u)):
            raise ValueError("game action must be a finite three-dimensional vector")
        return x, u

    def propagate(
        self,
        state: np.ndarray,
        action: np.ndarray,
        *,
        step_index: int = 0,
        perturbation=None,
    ) -> np.ndarray:
        """Advance the same state/action interface used by actual execution."""
        x, u = self.validate_state_action(state, action)
        if self.dynamics_backend == "twobody":
            from ..dynamics.twobody import step_relative_twobody

            return step_relative_twobody(
                x,
                u,
                dt=float(self.dt),
                n_mean=float(self.mean_motion),
                mu=float(self.mu_earth),
                step_index=int(step_index),
                perturbation=perturbation,
            )
        if self.dynamics_backend == "cw":
            A, B = self.discrete_A_B()
            return A @ x + B @ u
        raise ValueError("dynamics_backend must be 'twobody' or 'cw'")

    def stage_cost(
        self,
        state: np.ndarray,
        action: np.ndarray,
        *,
        stage: int,
        intent: Optional[str] = None,
    ) -> float:
        """Common payoff entry point for all three scenario parameterizations."""
        x, u = self.validate_state_action(state, action)
        chosen_intent = self.scenario if intent is None else str(intent)
        return self.payoff_stage(
            rel_pos=x[:3], rel_vel=x[3:], control=u, stage=stage, intent=chosen_intent
        )

    def payoff_stage(
        self,
        *,
        rel_pos: np.ndarray,
        rel_vel: np.ndarray,
        control: np.ndarray,
        stage: int,
        intent: str,
    ) -> float:
        """Instantaneous stage cost L(·) under scenario parameterization."""
        r = float(np.linalg.norm(rel_pos))
        v = float(np.linalg.norm(rel_vel))
        u = float(np.linalg.norm(control))
        w = self.stage_weights[min(max(stage, 0), len(self.stage_weights) - 1)]
        if intent == "intercept" or self.scenario == "intercept":
            return w * (r + 0.2 * v + 0.05 * u)
        if intent == "pursuit" or self.scenario == "pursuit":
            # Prefer closing rate + capture proximity.
            closing = -float(np.dot(rel_vel, rel_pos / max(r, 1e-9)))
            return w * (r - 2.0 * closing + 0.05 * u)
        # encircle
        ring = abs(r - float(self.encircle_radius_m))
        return w * (ring + 0.1 * v + 0.05 * u)

    def terminal_conditions_met(
        self,
        positions: Sequence[np.ndarray],
        target: np.ndarray,
        *,
        escape_gap_deg: Optional[float] = None,
    ) -> Dict[str, bool]:
        target = np.asarray(target, dtype=np.float64).reshape(3)
        dists = [
            float(np.linalg.norm(np.asarray(p, dtype=np.float64).reshape(3) - target))
            for p in positions
        ]
        captured = any(d <= float(self.capture_radius_m) for d in dists)
        encircled = False
        if escape_gap_deg is not None:
            encircled = (
                all(abs(d - self.encircle_radius_m) < 0.35 * self.encircle_radius_m for d in dists)
                and float(escape_gap_deg) <= float(self.max_escape_gap_deg)
            )
        return {
            "captured": captured,
            "encircled": encircled,
            "escaped": (not captured) and (not encircled),
        }


def make_scenario_game(
    scenario: ScenarioKind,
    player_ids: Sequence[str],
    *,
    roles: Optional[Mapping[str, PlayerRole]] = None,
    **kwargs,
) -> GameDefinition:
    roles = roles or {}
    players = [
        PlayerSpec(
            player_id=pid,
            role=roles.get(pid, "pursuer" if scenario != "pursuit" else "pursuer"),
        )
        for pid in player_ids
    ]
    return GameDefinition(scenario=scenario, players=players, **kwargs)
