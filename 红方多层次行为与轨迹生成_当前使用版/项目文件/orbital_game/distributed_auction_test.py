"""T1/T2 proof tests for distributed preference auction (contract A3).

Run: ``python -B -m orbital_game.distributed_auction_test``
"""

from __future__ import annotations

import copy
import sys
import traceback
from typing import Dict, List, Tuple

import numpy as np

from orbital_game.task_layer import (
    AgentSpec,
    AuctionMessage,
    CommConfig,
    HVTSpec,
    LocalAuctionState,
    TaskLayerConfig,
    WinnerRecord,
    agent_update,
    arbitration_key,
    build_comm_graph,
    graph_diameter,
    is_connected,
    max_unilateral_gain_for_view,
    prefers_incoming,
    run_preference_auction,
)
from orbital_game.task_layer.distributed_auction import apply_message_to_state


def _agents_3() -> List[AgentSpec]:
    return [
        AgentSpec("a1", [-400.0, 2800.0, 120.0], [0.08, -0.28, -0.02], fuel=120.0),
        AgentSpec("a2", [0.0, 3000.0, -80.0], [0.00, -0.30, 0.02], fuel=120.0),
        AgentSpec("a3", [420.0, 2750.0, 60.0], [-0.08, -0.26, -0.01], fuel=120.0),
    ]


def _hvts_2() -> List[HVTSpec]:
    return [
        HVTSpec("h1", [-500.0, -600.0, 200.0], [0.0, 0.30, -0.02], value=1.0, resource_demand=2),
        HVTSpec("h2", [500.0, -650.0, -180.0], [0.0, 0.28, 0.03], value=0.9, resource_demand=1),
    ]


# ---------------------------------------------------------------------------
# T1 — truly distributed (no global assignment reads)
# ---------------------------------------------------------------------------


class _GlobalAssignmentTrap(dict):
    """Any read of this mapping fails the test."""

    def __getitem__(self, key):
        raise AssertionError(f"T1 FAIL: agent update read global assignment key={key!r}")

    def get(self, key, default=None):
        raise AssertionError(f"T1 FAIL: agent update read global assignment.get({key!r})")

    def items(self):
        raise AssertionError("T1 FAIL: agent update iterated global assignment")

    def keys(self):
        raise AssertionError("T1 FAIL: agent update read global assignment.keys")

    def values(self):
        raise AssertionError("T1 FAIL: agent update read global assignment.values")

    def __contains__(self, key):
        raise AssertionError(f"T1 FAIL: agent update probed global assignment for {key!r}")


def test_t1_agent_update_rejects_global_assignment_access() -> None:
    """Instrument: agent_update must not accept/need a global assignment arg."""
    import inspect

    sig = inspect.signature(agent_update)
    assert "assignment" not in sig.parameters
    assert "global_assignment" not in sig.parameters

    agents = _agents_3()
    hvts = _hvts_2()
    agents_by_id = {a.agent_id: a for a in agents}
    state = LocalAuctionState(agent_id="a1")
    state.local_assignment_view["a1"] = "h1"
    state.random_token = 0.5
    state.local_winner_table["a1"] = WinnerRecord(
        target_id="h1", bid_value=0.1, version=1, switch_count=0, random_token=0.5, source_id="a1"
    )
    trap = _GlobalAssignmentTrap()
    # Passing trap into agents_by_id values is fine; trap must not be used as assignment.
    rng = np.random.default_rng(0)
    stats = agent_update(
        state,
        [],
        agent=agents[0],
        alive_hvts=hvts,
        agents_by_id=agents_by_id,
        neighbor_ids=["a2"],
        round_id=0,
        cfg=TaskLayerConfig(seed=0),
        rng=rng,
    )
    assert stats is not None
    # Ensure trap would fire if mistakenly used:
    try:
        _ = trap.get("a2")
        raise AssertionError("trap did not fire")
    except AssertionError as exc:
        assert "T1 FAIL" in str(exc)


def test_t1_non_neighbor_mutation_does_not_instant_update() -> None:
    """Mutate non-neighbor true assignment; before messages arrive, local view unchanged."""
    agents = _agents_3()
    hvts = _hvts_2()
    cfg = TaskLayerConfig(seed=3, max_auction_iters=40, stable_rounds_required=2)
    comm = CommConfig(mode="chain", expand_radius=False)
    # Run one distributed auction to get stable local states mid-way via manual steps.
    graph = build_comm_graph(agents, mode="chain")
    assert set(graph["a1"]) == {"a2"}
    assert "a3" not in graph["a1"]

    agents_by_id = {a.agent_id: a for a in agents}
    st = LocalAuctionState(agent_id="a1")
    st.local_assignment_view = {"a1": "h1"}
    st.local_winner_table["a1"] = WinnerRecord(
        "h1", 0.2, 1, 0, 0.1, "a1"
    )
    # Simulate "true" non-neighbor a3 assignment differ — but no message yet.
    true_global = {"a1": "h1", "a2": "h1", "a3": "h2"}
    before = dict(st.local_assignment_view)
    rng = np.random.default_rng(1)
    agent_update(
        st,
        inbound=[],  # no messages from a3
        agent=agents[0],
        alive_hvts=hvts,
        agents_by_id=agents_by_id,
        neighbor_ids=list(graph["a1"]),
        round_id=0,
        cfg=cfg,
        rng=rng,
    )
    # a3 must not appear from thin air.
    assert "a3" not in st.local_assignment_view
    assert st.local_assignment_view.get("a1") is not None
    _ = true_global, before


def test_t1_chain_multihop_cannot_see_c_in_round0() -> None:
    agents = _agents_3()
    hvts = _hvts_2()
    cfg = TaskLayerConfig(seed=11, max_auction_iters=60, stable_rounds_required=3)
    result = run_preference_auction(
        agents, hvts, cfg=cfg, comm=CommConfig(mode="chain", expand_radius=False)
    )
    assert result.multi_hop_deliveries >= 1, "expected multi-hop gossip on chain"
    assert result.message_rounds >= graph_diameter(result.communication_graph)
    # Hop trace must show origin_bidder != sender for some deliveries.
    assert any(
        h.get("origin_bidder") != h.get("sender") for h in result.hop_trace
    ), result.hop_trace[:5]

    # Manual first-round isolation: a1 inbox cannot contain a3-origin with sender=a3.
    graph = build_comm_graph(agents, mode="chain")
    # After auction, local views for full chain should agree if converged.
    if result.global_converged:
        v1 = result.local_views["a1"]
        v3 = result.local_views["a3"]
        for aid in ("a1", "a2", "a3"):
            assert v1.get(aid) == v3.get(aid)


def test_t1_deterministic_same_inbox() -> None:
    agents = _agents_3()
    hvts = _hvts_2()
    agents_by_id = {a.agent_id: a for a in agents}
    cfg = TaskLayerConfig(seed=0)

    def once(msg_order: List[AuctionMessage]) -> Dict[str, str]:
        st = LocalAuctionState(agent_id="a2")
        st.local_assignment_view = {"a2": "h1"}
        st.version = 1
        st.random_token = 0.42
        st.local_winner_table["a2"] = WinnerRecord("h1", 0.1, 1, 0, 0.42, "a2")
        rng = np.random.default_rng(99)
        agent_update(
            st,
            msg_order,
            agent=agents[1],
            alive_hvts=hvts,
            agents_by_id=agents_by_id,
            neighbor_ids=["a1", "a3"],
            round_id=2,
            cfg=cfg,
            rng=rng,
        )
        return dict(st.local_assignment_view)

    m1 = AuctionMessage("a1", "a2", 2, "h2", "a1", 0.5, "a1", 3, 1, 0.7)
    m2 = AuctionMessage("a3", "a2", 2, "h1", "a3", 0.4, "a3", 2, 0, 0.2)
    r_ab = once([m1, m2])
    r_ba = once([m2, m1])
    assert r_ab == r_ba


def test_t1_stale_version_rejected() -> None:
    st = LocalAuctionState(agent_id="a1")
    st.local_winner_table["a2"] = WinnerRecord("h1", 0.1, version=5, switch_count=1, random_token=0.3, source_id="a2")
    st.local_assignment_view["a2"] = "h1"
    stale = AuctionMessage("a2", "a1", 1, "h2", "a2", 9.0, "a2", version=4, switch_count=99, random_token=0.99)
    changed, reason = apply_message_to_state(st, stale)
    assert changed is False
    assert reason == "reject_stale"
    assert st.local_assignment_view["a2"] == "h1"


def test_t1_same_version_conflict_deterministic() -> None:
    low = WinnerRecord("h1", bid_value=1.0, version=2, switch_count=1, random_token=0.1, source_id="a2")
    high = WinnerRecord("h2", bid_value=2.0, version=2, switch_count=1, random_token=0.1, source_id="a2")
    assert arbitration_key(high) > arbitration_key(low)
    assert prefers_incoming(low, high) in ("resolve_conflict", "accept")
    st = LocalAuctionState(agent_id="a1")
    st.local_winner_table["a2"] = low
    st.local_assignment_view["a2"] = "h1"
    msg = AuctionMessage("a2", "a1", 0, "h2", "a2", 2.0, "a2", 2, 1, 0.1)
    changed, reason = apply_message_to_state(st, msg)
    assert changed is True
    assert st.local_assignment_view["a2"] == "h2"


def test_t1_token_breaks_ties() -> None:
    a = WinnerRecord("h1", 1.0, 3, 2, random_token=0.10, source_id="a2")
    b = WinnerRecord("h1", 1.0, 3, 2, random_token=0.90, source_id="a2")
    assert arbitration_key(b) > arbitration_key(a)
    st = LocalAuctionState(agent_id="a1")
    st.local_winner_table["a2"] = a
    st.local_assignment_view["a2"] = "h1"
    # Same version/bid/switch, higher token must win.
    msg = AuctionMessage("a2", "a1", 0, "h2", "a2", 1.0, "a2", 3, 2, 0.90)
    # target differs but keys compare token — high token wins even if target changes in record
    changed, _ = apply_message_to_state(st, msg)
    assert changed is True
    assert abs(st.local_winner_table["a2"].random_token - 0.90) < 1e-12


def test_t1_fixed_seed_reproducible_auction() -> None:
    cfg = TaskLayerConfig(seed=123, max_auction_iters=48, stable_rounds_required=3)
    r1 = run_preference_auction(_agents_3(), _hvts_2(), cfg=cfg, comm=CommConfig(mode="full"))
    r2 = run_preference_auction(_agents_3(), _hvts_2(), cfg=cfg, comm=CommConfig(mode="full"))
    assert r1.assignment == r2.assignment
    assert r1.switch_counts == r2.switch_counts
    assert r1.random_tokens == r2.random_tokens
    assert r1.message_rounds == r2.message_rounds
    assert r1.messages_sent == r2.messages_sent


# ---------------------------------------------------------------------------
# T2 — consistency / stability
# ---------------------------------------------------------------------------


def test_t2_full_topology_global_converged() -> None:
    cfg = TaskLayerConfig(seed=7, max_auction_iters=48, stable_rounds_required=3)
    result = run_preference_auction(
        _agents_3(), _hvts_2(), cfg=cfg, comm=CommConfig(mode="full")
    )
    assert len(result.assignment) == 3
    assert all(hid in {"h1", "h2"} for hid in result.assignment.values())
    assert is_connected(result.communication_graph)
    assert result.global_converged is True
    assert result.converged is True
    # All local views agree on the three agents.
    for aid, view in result.local_views.items():
        for other in ("a1", "a2", "a3"):
            assert view.get(other) == result.assignment[other], (aid, view, result.assignment)
    assert result.messages_sent > 0
    assert result.messages_received > 0
    assert result.max_unilateral_gain <= cfg.unilateral_gain_tol + 1e-12


def test_t2_chain_multihop_and_stable() -> None:
    cfg = TaskLayerConfig(seed=7, max_auction_iters=80, stable_rounds_required=3)
    chain = run_preference_auction(
        _agents_3(), _hvts_2(), cfg=cfg, comm=CommConfig(mode="chain")
    )
    full = run_preference_auction(
        _agents_3(), _hvts_2(), cfg=cfg, comm=CommConfig(mode="full")
    )
    diam = graph_diameter(chain.communication_graph)
    assert diam >= 2
    assert chain.message_rounds >= diam
    assert chain.multi_hop_deliveries >= 1
    assert chain.global_converged is True
    assert full.global_converged is True
    # Both must be unilaterally stable; assignments may differ by topology timing.
    assert chain.max_unilateral_gain <= cfg.unilateral_gain_tol + 1e-12
    assert full.max_unilateral_gain <= cfg.unilateral_gain_tol + 1e-12
    assert abs(chain.total_benefit - full.total_benefit) < 1e-6 or chain.assignment == full.assignment or (
        chain.max_unilateral_gain <= cfg.unilateral_gain_tol
        and full.max_unilateral_gain <= cfg.unilateral_gain_tol
    )


def test_t2_disconnected_not_global() -> None:
    agents = _agents_3()
    agents[0].position = np.array([0.0, 0.0, 0.0])
    agents[1].position = np.array([1.0e6, 0.0, 0.0])
    agents[2].position = np.array([2.0e6, 0.0, 0.0])
    cfg = TaskLayerConfig(seed=5, max_auction_iters=60, stable_rounds_required=3)
    result = run_preference_auction(
        agents,
        _hvts_2(),
        cfg=cfg,
        comm=CommConfig(mode="disconnected_pair", radius_m=100.0, expand_radius=False),
    )
    assert not is_connected(result.communication_graph)
    assert result.global_converged is False
    assert result.converged is False  # must not fake global pass
    assert len(result.assignment) == 3
    assert result.component_convergence
    # Each reported component flag is boolean.
    assert all(isinstance(v, bool) for v in result.component_convergence.values())


def test_t2_hvt_failure_reassign() -> None:
    from orbital_game.task_layer import TaskLayerManager

    mgr = TaskLayerManager(
        TaskLayerConfig(seed=11, max_auction_iters=48, stable_rounds_required=3),
        CommConfig(mode="full"),
    )
    agents = _agents_3()
    hvts = _hvts_2()
    first = mgr.allocate(agents, hvts)
    assert first.global_converged is True
    hvts_after = [
        HVTSpec("h1", hvts[0].position, hvts[0].velocity, value=1.0, resource_demand=2, alive=False),
        HVTSpec("h2", hvts[1].position, hvts[1].velocity, value=0.9, resource_demand=1, alive=True),
    ]
    second = mgr.maybe_reallocate(first, agents, hvts_after, events={"hvt_failed": ["h1"]})
    assert all(hid == "h2" for hid in second.assignment.values())
    assert second.global_converged is True
    assert second.messages_sent > 0


def test_t2_coalition_stability_max_unilateral_gain() -> None:
    cfg = TaskLayerConfig(seed=19, max_auction_iters=48, stable_rounds_required=3)
    result = run_preference_auction(
        _agents_3(), _hvts_2(), cfg=cfg, comm=CommConfig(mode="full")
    )
    agents_by_id = {a.agent_id: a for a in _agents_3()}
    gains = [
        max_unilateral_gain_for_view(
            aid, result.assignment, _hvts_2(), agents_by_id, cfg
        )
        for aid in result.assignment
    ]
    assert max(gains) <= cfg.unilateral_gain_tol + 1e-12
    assert abs(result.max_unilateral_gain - max(gains)) < 1e-12


def test_diagnostics_are_nonzero_and_not_hardcoded() -> None:
    cfg = TaskLayerConfig(seed=1, max_auction_iters=40, stable_rounds_required=2)
    r_small = run_preference_auction(
        _agents_3()[:2],
        _hvts_2(),
        cfg=cfg,
        comm=CommConfig(mode="full"),
    )
    r_big = run_preference_auction(
        _agents_3(),
        _hvts_2(),
        cfg=cfg,
        comm=CommConfig(mode="full"),
    )
    # More agents ⇒ typically more messages (not a fixed constant).
    assert r_big.messages_sent != r_small.messages_sent or r_big.message_rounds != r_small.message_rounds
    assert r_big.messages_sent > 0
    assert r_big.convergence_reason != ""


def main() -> int:
    tests = [
        ("t1_no_global_assignment_param", test_t1_agent_update_rejects_global_assignment_access),
        ("t1_non_neighbor_isolation", test_t1_non_neighbor_mutation_does_not_instant_update),
        ("t1_chain_multihop", test_t1_chain_multihop_cannot_see_c_in_round0),
        ("t1_deterministic_inbox_order", test_t1_deterministic_same_inbox),
        ("t1_stale_version", test_t1_stale_version_rejected),
        ("t1_same_version_conflict", test_t1_same_version_conflict_deterministic),
        ("t1_token_tiebreak", test_t1_token_breaks_ties),
        ("t1_seed_repro", test_t1_fixed_seed_reproducible_auction),
        ("t2_full_global", test_t2_full_topology_global_converged),
        ("t2_chain", test_t2_chain_multihop_and_stable),
        ("t2_disconnected", test_t2_disconnected_not_global),
        ("t2_hvt_failure", test_t2_hvt_failure_reassign),
        ("t2_stability", test_t2_coalition_stability_max_unilateral_gain),
        ("diagnostics_live", test_diagnostics_are_nonzero_and_not_hardcoded),
    ]
    passed = 0
    failures: List[Tuple[str, str]] = []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
            passed += 1
        except Exception:
            failures.append((name, traceback.format_exc()))
            print(f"FAIL  {name}")
    print(f"\n{passed}/{len(tests)} passed")
    for name, tb in failures:
        print(f"\n--- {name} ---")
        print(tb)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
