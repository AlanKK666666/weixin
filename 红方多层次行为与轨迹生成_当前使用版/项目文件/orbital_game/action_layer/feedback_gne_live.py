"""Select and apply the feedback-GNE solver for the live control path.

* ``enable_exact_coupled_gne=True`` → ``CoupledFeedbackNashSolver`` (C5-certifiable)
* otherwise, if ``enable_feedback_gne`` → heuristic ``FeedbackGNESolver``
  (explicitly not C5-certifiable)
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from .game_problem import GameProblem
from .types import ActionLayerConfig

STATE_DIM = 6


def apply_feedback_control(
    feedback_K: Mapping[str, np.ndarray],
    u_plan: Mapping[str, np.ndarray],
    x_plan: Mapping[str, np.ndarray],
    states: Mapping[str, np.ndarray],
    *,
    agent_order: Optional[Sequence[str]] = None,
) -> Dict[str, np.ndarray]:
    """Apply ``u = u_plan - K @ dx`` for local ``(3,6)`` or joint ``(3,6n)`` gains.

    Exact coupled GNE returns joint-state gains; heuristic GNE returns per-agent
    local gains.  Both must be representable on the live ADMM control path.
    """

    ids = [str(i) for i in (agent_order if agent_order is not None else feedback_K.keys())]
    ids = [i for i in ids if i in feedback_K and i in u_plan and i in states]
    if not ids:
        return {}

    sample_K = np.asarray(feedback_K[ids[0]], dtype=np.float64)
    joint = int(sample_K.shape[-1]) == STATE_DIM * len(ids)

    if joint:
        z = np.concatenate(
            [np.asarray(states[cid], dtype=np.float64).reshape(STATE_DIM) for cid in ids]
        )
        z_ref = np.concatenate(
            [
                np.asarray(x_plan.get(cid, states[cid]), dtype=np.float64).reshape(STATE_DIM)
                for cid in ids
            ]
        )
        dz = z - z_ref
        return {
            cid: np.asarray(u_plan[cid], dtype=np.float64).reshape(3)
            - np.asarray(feedback_K[cid], dtype=np.float64) @ dz
            for cid in ids
        }

    out: Dict[str, np.ndarray] = {}
    for cid in ids:
        x0 = np.asarray(states[cid], dtype=np.float64).reshape(STATE_DIM)
        xref = np.asarray(x_plan.get(cid, x0), dtype=np.float64).reshape(STATE_DIM)
        out[cid] = (
            np.asarray(u_plan[cid], dtype=np.float64).reshape(3)
            - np.asarray(feedback_K[cid], dtype=np.float64) @ (x0 - xref)
        )
    return out


def solve_feedback_gne_for_control(
    game: GameProblem,
    config: ActionLayerConfig,
    *,
    nominal_controls: Optional[Mapping[str, np.ndarray]] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Any]]:
    """Return ``(feedback_K, u_plan, x_plan, diagnostics)``.

    ``u_plan`` / ``x_plan`` are the first-step open-loop references used by
    ``u = clip(u_plan - K @ (x0 - x_plan))`` (local) or joint-state equivalent.
    """

    if bool(getattr(config, "enable_exact_coupled_gne", False)):
        from .feedback_gne_coupled import CoupledFeedbackNashSolver

        result = CoupledFeedbackNashSolver(
            game, config, nominal_controls=nominal_controls
        ).solve()
        feedback_K = {cid: K.copy() for cid, K in result.feedback_K.items()}
        u_plan = {
            cid: np.asarray(result.planned_controls[cid][0], dtype=np.float64).copy()
            for cid in result.planned_controls
        }
        x_plan = {
            cid: np.asarray(result.planned_states[cid][0], dtype=np.float64).copy()
            for cid in result.planned_states
        }
        diagnostics = dict(result.diagnostics)
        diagnostics["live_control_path"] = "exact_coupled_feedback_gne"
        diagnostics["certified_c5_candidate"] = True
        diagnostics["feedback_agent_order"] = list(game.ids)
        return feedback_K, u_plan, x_plan, diagnostics

    from .feedback_gne import FeedbackGNESolver

    result = FeedbackGNESolver(game, config, nominal_controls=nominal_controls).solve()
    feedback_K = {cid: K.copy() for cid, K in result.feedback_K.items()}
    u_plan = {cid: np.asarray(result.u_plan[cid], dtype=np.float64).copy() for cid in result.u_plan}
    x_plan = {cid: np.asarray(result.x_plan[cid], dtype=np.float64).copy() for cid in result.x_plan}
    diagnostics = dict(result.diagnostics)
    diagnostics["live_control_path"] = "heuristic_q_inflation_feedback"
    diagnostics["certified_c5_candidate"] = False
    diagnostics["feedback_agent_order"] = list(game.ids)
    return feedback_K, u_plan, x_plan, diagnostics


__all__ = ["apply_feedback_control", "solve_feedback_gne_for_control"]
