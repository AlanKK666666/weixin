"""Honest bookkeeping for prediction / optimisation / execution dynamics.

Never upgrade a mixed CW-execution / twobody-tagged plan into an
``end_to_end_twobody`` claim.
"""

from __future__ import annotations

from typing import Any, Dict


def describe_dynamics_contract(
    *,
    prediction_backend: str,
    optimization_dynamics: str,
    execution_backend: str,
    control_prediction: str,
    control_execution: str,
) -> Dict[str, Any]:
    pred = str(prediction_backend).lower()
    opt = str(optimization_dynamics).lower()
    exe = str(execution_backend).lower()
    cp = str(control_prediction).lower()
    ce = str(control_execution).lower()

    end_to_end = (
        pred == "twobody"
        and opt == "twobody"
        and exe == "twobody"
        and cp == "impulse_dv"
        and ce == "impulse_dv"
    )
    if end_to_end:
        label = "twobody_end_to_end_impulse"
        caveat = "prediction, optimisation and execution all use impulsive two-body coast"
    elif exe == "cw" and opt == "cw" and pred in {"cw", "twobody"}:
        if pred == "twobody" and opt == "cw":
            label = "cw_execution_with_twobody_tagged_cw_linearized_plan"
            caveat = (
                "cannot claim twobody end-to-end: plan is CW-linearized and "
                "execution is CW ZOH acceleration"
            )
        else:
            label = "cw_end_to_end_zoh"
            caveat = "prediction and execution use CW; control is ZOH acceleration"
    else:
        label = f"mixed_pred={pred}_opt={opt}_exe={exe}"
        caveat = (
            "cannot claim twobody end-to-end: prediction / optimisation / "
            "execution backends disagree"
        )

    return {
        "prediction_backend": pred,
        "optimization_dynamics": opt,
        "execution_backend": exe,
        "control_prediction": cp,
        "control_execution": ce,
        "end_to_end_twobody": bool(end_to_end),
        "honest_label": label,
        "caveat": caveat,
    }


__all__ = ["describe_dynamics_contract"]
