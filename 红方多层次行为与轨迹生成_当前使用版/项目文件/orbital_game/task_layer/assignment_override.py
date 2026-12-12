"""Re-score engineering assignment interventions without claiming auction consensus."""
from dataclasses import replace
from .auction import _build_result
from .distributed_auction import max_unilateral_gain_for_view


def evaluate_assignment_override(previous, assignment, agents, hvts, cfg, reason):
    alive_agents = {a.agent_id: a for a in agents if a.alive}
    alive_hvts = {h.hvt_id: h for h in hvts if h.alive}
    if set(assignment) != set(alive_agents) or not set(assignment.values()) <= set(alive_hvts):
        raise ValueError("Assignment override must cover exactly the live agents and live targets")
    scored = _build_result(dict(assignment), list(alive_agents.values()), list(alive_hvts.values()), cfg,
        auction_rounds=previous.auction_rounds, switch_counts=previous.switch_counts,
        random_tokens=previous.random_tokens, converged=False,
        communication_graph=previous.communication_graph, include_baselines=False)
    gain = max((max_unilateral_gain_for_view(aid, assignment, list(alive_hvts.values()), alive_agents, cfg)
        for aid in assignment), default=0.)
    return replace(previous, assignment=scored.assignment, coalitions=scored.coalitions,
        coalition_values=scored.coalition_values, individual_utilities=scored.individual_utilities,
        demand_mismatch=scored.demand_mismatch, total_benefit=scored.total_benefit,
        converged=False, global_converged=False, component_convergence={},
        max_unilateral_gain=float(gain), convergence_reason="engineering_override_not_auction_consensus",
        reallocation_reason=reason, marginal_contributions={}, baseline_comparisons=None,
        assignment_origin="engineering_override", pre_intervention_assignment=dict(previous.assignment),
        intervention_changes=sum(previous.assignment.get(a) != h for a, h in assignment.items()))
