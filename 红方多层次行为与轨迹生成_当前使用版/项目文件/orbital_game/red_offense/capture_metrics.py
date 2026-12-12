"""Distinguish an individual target capture from completion of a mission."""
from collections.abc import Mapping


def capture_metrics(spacecraft: Mapping) -> dict:
    targets = {cid: c for cid, c in spacecraft.items()
               if c.get("is_hvt") or c.get("role") == "blue_hvt"}
    statuses = {cid: str(c["status"]) for cid, c in targets.items()}
    captured = sorted(cid for cid, status in statuses.items() if status == "captured")
    outstanding = sorted(cid for cid, status in statuses.items() if status != "captured")
    total = len(targets)
    return {
        "any_hvt_captured": bool(captured),
        "all_hvts_captured": bool(total and not outstanding),
        "mission_capture_success": bool(total and not outstanding),
        "hvt_count": total, "hvt_captured_count": len(captured),
        "hvt_capture_fraction": len(captured)/total if total else None,
        "outstanding_hvt_ids": outstanding, "hvt_terminal_statuses": statuses,
    }


def episode_capture_success(row: Mapping) -> bool:
    """No timeout or partial multi-target capture may count as mission success.

    Legacy single-target rows remain readable. Multi-target rows without counts
    are unverified, not silently promoted using the old `any captured` boolean.
    """
    truthy = lambda x: str(x).lower() in ("true", "1", "yes")
    if row.get("outcome") not in (None, "", "hvt_captured"):
        return False
    try:
        count = int(row.get("hvt_count") or 1)
        multi = count > 1 or str(row.get("scenario_tag", "")).startswith("multi_hvt")
        if multi:
            captured = int(row.get("hvt_captured_count", -1))
            return count > 1 and captured == count and truthy(row.get("all_hvts_captured"))
    except (TypeError, ValueError):
        return False
    return truthy(row.get("mission_capture_success", row.get("hvt_captured")))
