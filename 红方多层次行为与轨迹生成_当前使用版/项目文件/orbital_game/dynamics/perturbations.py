"""Physical perturbations with explicit legacy LVLH and multisource ECI paths.

Units
-----
* Positions: metres (m)
* Velocities: m/s
* Accelerations returned by models: m/s² in the chief LVLH frame
* ``j2``: dimensionless Earth J2 coefficient
* ``drag_accel_mps2``: constant atmospheric drag acceleration magnitude (m/s²)
  opposing the relative in-track velocity (LVLH y), or along ``-v_rel_hat``
  when relative speed is non-negligible.

These accelerations enter discrete prediction as an additive impulse
``a * dt`` on the velocity coordinates after the free/coast map (or inside
the nonlinear two-body step).  They are **not** process-noise scalars.

The opt-in ``multisource`` model instead evaluates absolute ECI J2, geocentric
Sun/Moon gravity and solar pressure continuously at RK4 substage epochs.
It requires an explicit ephemeris table; it cannot use the legacy impulse API.
"""

from __future__ import annotations

from dataclasses import dataclass,field
from typing import Literal, Optional

import numpy as np

from .twobody import MU_EARTH

PerturbationModelName = Literal["none", "j2", "constant_drag", "j2_plus_drag", "multisource"]


@dataclass(frozen=True)
class PerturbationConfig:
    """Physical perturbation knobs (SI units as documented above)."""

    model: PerturbationModelName = "none"
    # Earth J2 (WGS84-ish); only used when model includes j2.
    j2: float = 1.08263e-3
    earth_radius_m: float = 6.378137e6
    # Constant drag acceleration magnitude in LVLH (m/s²).
    drag_accel_mps2: float = 0.0
    # Optional scale on J2 relative acceleration (dimensionless).
    j2_scale: float = 1.0
    ephemeris: dict = field(default_factory=dict)
    epoch_seconds: float = 0.0
    integration_step_s: float = 1.0
    srp_area_mass_m2_kg: float = 0.0
    srp_cr: float = 1.0
    solar_pressure_n_m2: float = 4.56e-6
    sun_radius_m: float = 6.957e8

    def __post_init__(self):
        if self.model not in ("none","j2","constant_drag","j2_plus_drag","multisource"):
            raise ValueError("unknown perturbation model")
        if self.model=="multisource":
            from .celestial import TableEphemeris
            TableEphemeris(self.ephemeris)
            for name in ("j2","earth_radius_m","j2_scale","integration_step_s","srp_area_mass_m2_kg","srp_cr","solar_pressure_n_m2","sun_radius_m"):
                if not np.isfinite(getattr(self,name)) or getattr(self,name)<0:raise ValueError("invalid multisource parameter: "+name)
            if min(self.integration_step_s,self.earth_radius_m,self.sun_radius_m)<=0 or not np.isfinite(self.epoch_seconds):
                raise ValueError("invalid integration step, body radius or epoch")
            if self.drag_accel_mps2!=0:raise ValueError("multisource does not silently add the legacy relative-velocity drag model")


def j2_relative_accel_lvlh(
    state: np.ndarray,
    *,
    n_mean: float,
    j2: float = 1.08263e-3,
    earth_radius_m: float = 6.378137e6,
    mu: float = MU_EARTH,
    scale: float = 1.0,
) -> np.ndarray:
    """Approximate differential J2 acceleration in circular-chief LVLH (m/s²).

    Uses the standard first-order Hill-frame J2 gradient about a circular
    equatorial chief of mean motion ``n_mean``.
    """

    x, y, z = (float(v) for v in np.asarray(state, dtype=np.float64).reshape(6)[:3])
    a = (mu / max(n_mean * n_mean, 1.0e-30)) ** (1.0 / 3.0)
    # Mean orbital rate factors.
    # Differential acceleration gradient has units 1/s^2. Using mu/a^4
    # introduced an extra inverse metre and suppressed J2 by ~7e6 in LEO.
    k = 1.5 * j2 * (mu / max(a**3, 1.0e-12)) * (earth_radius_m / max(a, 1.0e-12)) ** 2
    # Relative J2 linear map (equatorial chief): classic Clohessy–Wiltshire+J2.
    ax = k * (4.0 * x + 0.0 * y)  # radial stretch
    ay = -k * y
    az = -3.0 * k * z
    return scale * np.array([ax, ay, az], dtype=np.float64)


def constant_drag_accel_lvlh(
    state: np.ndarray,
    *,
    drag_accel_mps2: float,
) -> np.ndarray:
    """Constant-magnitude drag acceleration in LVLH (m/s²).

    Opposes the relative velocity when ``||v||`` is meaningful; otherwise
    defaults to the −ŷ (anti-velocity for near-circular relative drift) axis.
    """

    mag = float(drag_accel_mps2)
    if mag <= 0.0:
        return np.zeros(3, dtype=np.float64)
    vel = np.asarray(state, dtype=np.float64).reshape(6)[3:]
    speed = float(np.linalg.norm(vel))
    if speed > 1.0e-9:
        direction = -vel / speed
    else:
        direction = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    return mag * direction


def perturbation_accel_lvlh(
    state: np.ndarray,
    *,
    n_mean: float,
    config: Optional[PerturbationConfig] = None,
    mu: float = MU_EARTH,
) -> np.ndarray:
    """Return total LVLH perturbation acceleration (m/s²) for ``config``."""

    cfg = config or PerturbationConfig()
    model = str(cfg.model)
    if model=="multisource":raise ValueError("multisource forces require absolute-time ECI integration, not a frozen LVLH impulse")
    accel = np.zeros(3, dtype=np.float64)
    if model in ("j2", "j2_plus_drag"):
        accel = accel + j2_relative_accel_lvlh(
            state,
            n_mean=n_mean,
            j2=float(cfg.j2),
            earth_radius_m=float(cfg.earth_radius_m),
            mu=mu,
            scale=float(cfg.j2_scale),
        )
    if model in ("constant_drag", "j2_plus_drag"):
        accel = accel + constant_drag_accel_lvlh(
            state, drag_accel_mps2=float(cfg.drag_accel_mps2)
        )
    return accel


def perturbation_delta_v(
    state: np.ndarray,
    *,
    dt: float,
    n_mean: float,
    config: Optional[PerturbationConfig] = None,
    mu: float = MU_EARTH,
) -> np.ndarray:
    """Integrated perturbation impulse ``a * dt`` (m/s) over one discrete step."""

    return perturbation_accel_lvlh(state, n_mean=n_mean, config=config, mu=mu) * float(dt)


__all__ = [
    "PerturbationConfig",
    "PerturbationModelName",
    "constant_drag_accel_lvlh",
    "j2_relative_accel_lvlh",
    "perturbation_accel_lvlh",
    "perturbation_delta_v",
]
