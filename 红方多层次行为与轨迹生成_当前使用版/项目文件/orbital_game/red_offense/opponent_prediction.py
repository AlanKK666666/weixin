"""Conditional rule forecasts; never consume future observations or events.

Blue stays rule controlled. Red uses its current behavior command once and then
coasts in this nominal forecast. The result is not an adversarial guarantee or
a joint game solution; each new observation rebuilds it.
"""
from dataclasses import replace
import numpy as np

from .policies import compute_blue_opposition
from .scripted_events import event_step_of


def predict_rule_blue_states(inp, scenario, blue_dv, red_dv, *, A, B, horizon,
                             dynamics_backend="cw", n_mean=None, perturbation=None):
    # Past maneuver/spawn anchors are observable; scheduled future events are
    # deliberately hidden, even though the offline scenario contains them.
    known = replace(scenario, scripted_events=tuple(
        e for e in scenario.scripted_events if event_step_of(e) <= inp.step))
    current = inp
    blue={**inp.defenders,**(inp.hvts or {inp.hvt.craft_id:inp.hvt})}
    trajectories = {cid: [np.r_[c.position,c.velocity]] for cid, c in blue.items() if c.alive}
    cap = min(scenario.limits.max_impulse, scenario.limits.max_accel * inp.dt)
    if dynamics_backend == "twobody":
        from ..dynamics.twobody import step_relative_twobody
        if n_mean is None:raise ValueError("two-body forecast requires mean motion")
        cap = scenario.limits.max_impulse
    elif dynamics_backend != "cw":
        raise ValueError("unsupported forecast dynamics")

    def advance(craft, commands):
        if not craft.alive:
            return craft
        dv = np.asarray(commands.get(craft.craft_id, np.zeros(3)), dtype=float).copy()
        budget = min(cap, max(craft.fuel, 0.)) if craft.status == "active" else 0.
        magnitude = float(np.linalg.norm(dv))
        if magnitude > budget:
            dv *= budget / magnitude
        x = np.r_[craft.position, craft.velocity]
        if dynamics_backend == "twobody":
            state = step_relative_twobody(x, dv, dt=inp.dt, n_mean=n_mean,
                start_time_sec=current.time + float(getattr(perturbation,"epoch_seconds",0.)),
                perturbation=perturbation)
        else:
            state = A @ x + B @ dv
        fuel = max(0., craft.fuel - float(np.linalg.norm(dv)))
        return replace(craft, position=state[:3], velocity=state[3:], fuel=fuel,
                       status="fuel_depleted" if fuel <= 1e-12 else craft.status)

    for k in range(horizon):
        commands = blue_dv if k == 0 else compute_blue_opposition(current, known)[0]
        attackers = {cid: advance(c, red_dv if k == 0 else {}) for cid, c in current.attackers.items()}
        defenders = {cid: advance(c, commands) for cid, c in current.defenders.items()}
        hvts = {cid: advance(c, commands) for cid, c in
                (current.hvts or {current.hvt.craft_id: current.hvt}).items()}
        current = replace(current, attackers=attackers, defenders=defenders, hvts=hvts,
                          hvt=hvts[current.hvt.craft_id], step=inp.step+k+1,
                          time=inp.time+(k+1)*inp.dt, events_this_step=())
        for cid in trajectories:
            craft=defenders[cid] if cid in defenders else hvts[cid]
            trajectories[cid].append(np.r_[craft.position,craft.velocity])
    return {cid: np.asarray(states) for cid, states in trajectories.items()}


def predict_rule_defenders(inp, scenario, blue_dv, red_dv, *, A, B, horizon, **physics):
    states=predict_rule_blue_states(inp,scenario,blue_dv,red_dv,A=A,B=B,horizon=horizon,**physics)
    return {cid:x[:,:3] for cid,x in states.items() if cid in inp.defenders}
