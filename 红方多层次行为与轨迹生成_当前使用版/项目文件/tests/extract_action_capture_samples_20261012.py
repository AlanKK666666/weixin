"""Deterministic directional samples from midterm seed-101 raw trajectories."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "deliverables" / "midterm_alignment_20261003"
STRATEGIES = ("single_target_focus", "decoy_induction", "encircle")
GROUPS = ("business_rule_v1", "business_open_v1", "business_feedback_v1")
SCENE_RED = {"A": ("R01", "R02", "R03", "R04"), "B": ("R05", "R06", "R07"),
             "C": ("R08", "R09", "R10")}
SCENE_HVT = {"A": "H01", "B": "H02", "C": "H03"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_raw(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def phase_of(decision: dict, scene: str, craft_id: str):
    meta = (decision.get("behavior_diagnostics") or {}).get(scene, {}).get("red_meta", {})
    return (meta.get(craft_id) or {}).get("strategy_phase")


def nearest_hvt(decision: dict, scene: str) -> float:
    craft = decision["spacecraft"] if "spacecraft" in decision else None
    # Prefer recorded scene metrics / frame payloads when present.
    frame_craft = decision.get("craft_states") or decision.get("spacecraft")
    if frame_craft is None:
        # Midterm raw stores distances indirectly via solver/behavior; use X if present.
        return float("nan")
    hvt = SCENE_HVT[scene]
    reds = SCENE_RED[scene]
    hp = np.asarray(frame_craft[hvt]["pos"] if isinstance(frame_craft[hvt], dict)
                    else frame_craft[hvt][:3], dtype=float)
    dists = []
    for rid in reds:
        rp = np.asarray(frame_craft[rid]["pos"] if isinstance(frame_craft[rid], dict)
                        else frame_craft[rid][:3], dtype=float)
        dists.append(float(np.linalg.norm(rp - hp)))
    return min(dists) if dists else float("nan")


def trajectory_distances(raw: dict, scene: str) -> list[tuple[int, float]]:
    """Use exported trajectory-equivalent decisions/history if available."""
    series = []
    # Prefer scene_metrics companion when reading raw alone is incomplete.
    return series


def pick_indices(raw: dict, scene: str, traj_rows: list[dict]) -> dict:
    """Select initial, phase-switch, closest-approach, pre-intercept, braking frames."""
    n = len(raw["decisions"])
    phases = []
    for i, d in enumerate(raw["decisions"]):
        scene_phases = set()
        for rid in SCENE_RED[scene]:
            p = phase_of(d, scene, rid)
            if p:
                scene_phases.add(p)
        phases.append(sorted(scene_phases))

    switches = []
    for i in range(1, n):
        if phases[i] != phases[i - 1]:
            switches.append(i - 1)
            switches.append(i)

    # Distances from companion trajectory rows (frame, scene filtered).
    dist = []
    for row in traj_rows:
        if row["scene"] != scene:
            continue
        dist.append((int(row["frame_id"]), float(row["nearest_hvt_distance_m"])))
    closest_frame = min(dist, key=lambda x: x[1])[0] if dist else 0

    intercept_frames = []
    for e in raw.get("events", []):
        if e.get("type") == "blue_intercept" and e.get("scene") == scene:
            # first frame strictly before intercept time
            t = float(e.get("time_s", 0.0))
            frame = max(0, int(round(t / float(raw["decisions"][0].get("dt_s", 10.0)))) - 1)
            intercept_frames.append(frame)

    # Braking: rule impulse much smaller than previous while still closing, or phase capture.
    braking = []
    prev_norm = None
    for i, d in enumerate(raw["decisions"]):
        u = np.asarray(d["U_red"], dtype=float)
        # Sum norms of scene reds by fixed ID order in ALL_IDS: R01..R10 indices 0..9
        ids = SCENE_RED[scene]
        # U_red rows follow RED_IDS order
        red_index = {"R01": 0, "R02": 1, "R03": 2, "R04": 3, "R05": 4, "R06": 5,
                     "R07": 6, "R08": 7, "R09": 8, "R10": 9}
        norms = [float(np.linalg.norm(u[red_index[r]])) for r in ids]
        total = sum(norms)
        if prev_norm is not None and prev_norm > 1e-3 and total < 0.25 * prev_norm:
            if any(p in ("close", "capture", "strike", "approach") for p in phases[i]):
                braking.append(i)
        prev_norm = total
        if any(p == "capture" for p in phases[i]):
            braking.append(i)

    selected = {
        "initial": 0,
        "phase_switch_before_after": sorted(set(switches))[:6],
        "closest_approach": int(closest_frame),
        "before_first_blue_intercept": (min(intercept_frames) if intercept_frames else None),
        "braking_or_capture": sorted(set(braking))[:4],
    }
    # Flatten unique ordered sample indices
    order = []
    for key in ("initial", "closest_approach", "before_first_blue_intercept"):
        val = selected[key]
        if val is not None:
            order.append(int(val))
    order.extend(selected["phase_switch_before_after"])
    order.extend(selected["braking_or_capture"])
    selected["sample_frame_ids"] = sorted(set(max(0, min(n - 1, i)) for i in order))
    selected["phase_histogram"] = {}
    for ps in phases:
        tag = "|".join(ps) if ps else "unknown"
        selected["phase_histogram"][tag] = selected["phase_histogram"].get(tag, 0) + 1
    return selected


def nearest_series_from_metrics(path: Path, scene: str) -> list[dict]:
    metrics = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for i, point in enumerate(metrics[scene]["series"]):
        rows.append({"frame_id": i, "scene": scene,
                     "nearest_hvt_distance_m": point["nearest_hvt_distance_m"]})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    catalog = {"seed": 101, "source_root": str(SRC.relative_to(ROOT)).replace("\\", "/"),
               "groups": {}, "note": "Deterministic frames from frozen midterm raw data; rule success retained as control."}
    for group in GROUPS:
        catalog["groups"][group] = {}
        for strategy in STRATEGIES:
            folder = SRC / group / f"{strategy}_seed101"
            raw_path = folder / "raw.json.gz"
            metrics_path = folder / "scene_metrics.json"
            raw = load_raw(raw_path)
            metrics_rows = []
            if metrics_path.exists():
                for scene in ("A", "B", "C"):
                    metrics_rows.extend(nearest_series_from_metrics(metrics_path, scene))
            entry = {
                "raw_sha256": sha(raw_path),
                "metrics_sha256": sha(metrics_path) if metrics_path.exists() else None,
                "frames": len(raw["decisions"]),
                "scenes": {},
                "events": raw.get("events", []),
                "summary_events": json.loads((folder / "summary.json").read_text(encoding="utf-8")).get("events", {}),
            }
            samples = {}
            for scene in ("A", "B", "C"):
                scene_rows = [r for r in metrics_rows if r["scene"] == scene]
                picked = pick_indices(raw, scene, scene_rows)
                # Materialize compact decision excerpts
                excerpts = []
                for fid in picked["sample_frame_ids"]:
                    d = raw["decisions"][fid]
                    excerpts.append({
                        "frame_id": fid,
                        "time_s": d.get("time_s", fid * float(d.get("dt_s") or 10.0)),
                        "phases": {cid: phase_of(d, scene, cid) for cid in SCENE_RED[scene]},
                        "U_red_scene": {cid: d["U_red"][{"R01": 0, "R02": 1, "R03": 2, "R04": 3,
                                                         "R05": 4, "R06": 5, "R07": 6, "R08": 7,
                                                         "R09": 8, "R10": 9}[cid]]
                                        for cid in SCENE_RED[scene]},
                        "solver_diagnostics_keys": sorted((d.get("solver_diagnostics") or {}).get(scene, {}).keys())
                        if isinstance((d.get("solver_diagnostics") or {}).get(scene, {}), dict) else [],
                    })
                entry["scenes"][scene] = picked
                samples[scene] = excerpts
            sample_path = out / f"{group}__{strategy}_seed101_samples.json"
            sample_path.write_text(json.dumps({
                "group": group, "strategy": strategy, "seed": 101,
                "raw_sha256": entry["raw_sha256"], "scenes": entry["scenes"], "excerpts": samples,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            entry["sample_file"] = sample_path.name
            catalog["groups"][group][strategy] = entry
    (out / "catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "groups": list(GROUPS), "strategies": list(STRATEGIES),
                      "catalog": str(out / "catalog.json")}))


if __name__ == "__main__":
    main()
