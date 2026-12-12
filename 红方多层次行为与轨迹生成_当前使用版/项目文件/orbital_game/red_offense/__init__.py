"""Red-attacker, blue-defender small-scale 3-D orbital scenarios.

This package is intentionally independent from the legacy blue-attacker 10v10
environment.  It reuses the same CW/RK4 dynamics implementation while exposing
role-neutral observations and a red-offense policy interface.
"""

from .environment import RedOffenseEnv
from .interface import (
    CraftView,
    RedOffensePolicy,
    RedPolicyInput,
    RedPolicyOutput,
    ReferenceState,
    parse_policy_input,
)
from .policies import create_red_policy, periodic_reference_state
from .runner import EpisodeResult, run_red_offense_episode, run_scenario_matrix
from .types import (
    Behavior,
    CraftConfig,
    CraftRole,
    CraftStatus,
    LimitsConfig,
    PeriodicReference,
    ScenarioSpec,
    load_scenario,
    scenario_from_dict,
)

__all__ = [
    "Behavior",
    "CraftConfig",
    "CraftRole",
    "CraftStatus",
    "LimitsConfig",
    "PeriodicReference",
    "ScenarioSpec",
    "load_scenario",
    "scenario_from_dict",
    "CraftView",
    "RedOffensePolicy",
    "RedPolicyInput",
    "RedPolicyOutput",
    "ReferenceState",
    "parse_policy_input",
    "RedOffenseEnv",
    "create_red_policy",
    "periodic_reference_state",
    "EpisodeResult",
    "run_red_offense_episode",
    "run_scenario_matrix",
]
