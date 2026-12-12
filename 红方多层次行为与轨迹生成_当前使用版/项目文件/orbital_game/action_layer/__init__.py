"""Role-neutral trajectory action layer for orbital-game policies.

The behaviour layer supplies assignments, intents, and reference trajectories.
This package converts them to executable three-dimensional delta-v commands by
rule passthrough, open-loop ALM/Newton (C3 Nash when blue decision vars exist),
feedback GNE (C5), or relative-trajectory ADMM (C6).
"""

from .controller import (
    ActionLayerController,
    resolve_control_backend,
    resolve_control_backend_with_reason,
)
from .types import (
    ACTION_BACKENDS,
    ActionCraftState,
    ActionLayerConfig,
    ActionLayerInput,
    ActionLayerResult,
)

__all__ = [
    "ACTION_BACKENDS",
    "ActionCraftState",
    "ActionLayerConfig",
    "ActionLayerController",
    "ActionLayerInput",
    "ActionLayerResult",
    "resolve_control_backend",
    "resolve_control_backend_with_reason",
]
