"""Validated scripted events for red-offense scenarios."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple

ALLOWED_EVENT_TYPES = frozenset(
    {
        "hvt_fail",
        "hvt_failed",
        "despawn_hvt",
        "hvt_spawn",
        "spawn_hvt",
        "hvt_add",
        "hvt_maneuver",
        "hvt_relocate",
        "hvt_move",
        "hvt_value_change",
        "comm_degrade",
        "topology_switch",
        "packet_loss_change",
        "delay_change",
    }
)

_KNOWN_KEYS = frozenset(
    {
        "type",
        "event_type",
        "step",
        "at_step",
        "craft_id",
        "hvt_id",
        "detail",
        "mode",
        "topology",
        "drop_prob",
        "packet_loss",
        "delay_rounds",
        "delay",
        "radius_m",
        "position",
        "velocity",
        "fuel",
        "value",
        "resource_demand",
        "delta_position",
        "delta_velocity",
    }
)


def event_type_of(event: Mapping[str, Any]) -> str:
    raw = event.get("type", event.get("event_type", None))
    if raw is None:
        raise ValueError("scripted event missing required key 'type' (or alias 'event_type')")
    return str(raw)


def event_step_of(event: Mapping[str, Any]) -> int:
    raw = event.get("step", event.get("at_step", None))
    if raw is None:
        raise ValueError(f"scripted event {event_type_of(event)!r} missing 'step' (or 'at_step')")
    return int(raw)


def normalize_scripted_event(event: Mapping[str, Any], *, index: int = 0) -> Dict[str, Any]:
    """Validate and normalize one scripted event; unknown keys raise."""

    unknown = set(event.keys()) - _KNOWN_KEYS
    if unknown:
        raise ValueError(
            f"scenario.scripted_events[{index}] has unknown fields {sorted(unknown)}; "
            f"allowed={sorted(_KNOWN_KEYS)}"
        )
    et = event_type_of(event)
    if et not in ALLOWED_EVENT_TYPES:
        raise ValueError(
            f"scenario.scripted_events[{index}] type={et!r} not in {sorted(ALLOWED_EVENT_TYPES)}"
        )
    step = event_step_of(event)
    out: Dict[str, Any] = {"type": et, "step": step}
    for key in (
        "craft_id",
        "hvt_id",
        "detail",
        "mode",
        "topology",
        "drop_prob",
        "packet_loss",
        "delay_rounds",
        "delay",
        "radius_m",
        "position",
        "velocity",
        "fuel",
        "value",
        "resource_demand",
        "delta_position",
        "delta_velocity",
    ):
        if key in event:
            out[key] = event[key]
    # Canonical aliases.
    if "packet_loss" in out and "drop_prob" not in out:
        out["drop_prob"] = out["packet_loss"]
    if "delay" in out and "delay_rounds" not in out:
        out["delay_rounds"] = out["delay"]
    if "topology" in out and "mode" not in out:
        out["mode"] = out["topology"]
    return out


def normalize_scripted_events(events: Sequence[Mapping[str, Any]]) -> Tuple[Dict[str, Any], ...]:
    return tuple(normalize_scripted_event(ev, index=i) for i, ev in enumerate(events))


def events_at_step(
    scripted_events: Sequence[Mapping[str, Any]],
    step: int,
) -> List[Dict[str, Any]]:
    hit: List[Dict[str, Any]] = []
    for raw in scripted_events:
        ev = normalize_scripted_event(raw)
        if event_step_of(ev) == int(step):
            hit.append(ev)
    return hit


class CommRuntimeState:
    """Mutable communication parameters shared across task/decision/action."""

    def __init__(
        self,
        *,
        mode: str = "full",
        radius_m: float = 50_000.0,
        drop_prob: float = 0.0,
        delay_rounds: int = 0,
    ) -> None:
        self.mode = str(mode)
        self.radius_m = float(radius_m)
        self.drop_prob = float(drop_prob)
        self.delay_rounds = int(delay_rounds)
        self.history: List[Dict[str, Any]] = []

    def snapshot(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "radius_m": self.radius_m,
            "drop_prob": self.drop_prob,
            "delay_rounds": self.delay_rounds,
        }

    def apply_events(self, events: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        """Apply comm-related events; return before/after records."""

        applied: List[Dict[str, Any]] = []
        for ev in events:
            et = event_type_of(ev)
            if et not in ("comm_degrade", "topology_switch", "packet_loss_change", "delay_change"):
                continue
            before = self.snapshot()
            if et == "comm_degrade":
                self.mode = str(ev.get("mode") or "chain")
                self.drop_prob = float(ev.get("drop_prob", max(self.drop_prob, 0.25)))
                self.delay_rounds = int(ev.get("delay_rounds", max(self.delay_rounds, 1)))
                if "radius_m" in ev:
                    self.radius_m = float(ev["radius_m"])
            elif et == "topology_switch":
                self.mode = str(ev.get("mode") or ev.get("topology") or "chain")
                if "radius_m" in ev:
                    self.radius_m = float(ev["radius_m"])
            elif et == "packet_loss_change":
                self.drop_prob = float(ev.get("drop_prob", ev.get("packet_loss", self.drop_prob)))
            elif et == "delay_change":
                self.delay_rounds = int(ev.get("delay_rounds", ev.get("delay", self.delay_rounds)))
            after = self.snapshot()
            rec = {"type": et, "before": before, "after": after, "step": event_step_of(ev)}
            self.history.append(rec)
            applied.append(rec)
        return applied
