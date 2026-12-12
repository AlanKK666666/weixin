"""OrbitalFormer-10v10: Physics-Biased Coalition Transformer with GRPO for 10v10 Orbital Grouping.

A standalone, non-autoregressive deep learning + game-theoretic framework
specifically engineered for general 10v10 spacecraft cluster task grouping.
"""

from .dynamics import CWConfig, NonlinearTwoBodyJ2Solver, OrbitalCWSolver
from .orbital_former import OrbitalFormer
from .potential_game import GameConfig, OrbitalPotentialGame
from .scenarios import Scenario10v10, export_public_frame_json, generate_10v10_scenario, load_song_10v10

__all__ = [
    "CWConfig",
    "OrbitalCWSolver",
    "NonlinearTwoBodyJ2Solver",
    "GameConfig",
    "OrbitalPotentialGame",
    "OrbitalFormer",
    "Scenario10v10",
    "generate_10v10_scenario",
    "load_song_10v10",
    "export_public_frame_json",
]
