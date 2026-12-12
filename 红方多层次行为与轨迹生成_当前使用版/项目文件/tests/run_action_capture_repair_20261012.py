"""Capture-repair: directed math ablation, seed101 business, full revalidation."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import pickle
import traceback
import zipfile
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliverables" / "action_capture_repair_20261012"
MIDTERM = ROOT / "deliverables" / "midterm_alignment_20261003"
STRATEGIES = ("single_target_focus", "decoy_induction", "encircle")
SEEDS = (101, 211, 307)

import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orbital_game.action_layer.types import ActionLayerConfig
from orbital_game.action_layer.game_problem import build_game_problem_from_action_input
from orbital_game.action_layer.open_loop_nash import OpenLoopNashSolver
from orbital_game.red_offense.environment import RedOffenseEnv
from orbital_game.red_offense.midterm_action import MidtermActionMemory, evidence_digest
from orbital_game.red_offense.midterm_integration import (
    ALL_IDS, SCENE_IDS, MidtermConfig, MidtermFrame, MidtermThreeSceneRunner,
)
from orbital_game.red_offense.runner import _build_action_problem, _jsonable
from orbital_game.examples.run_midterm_20261001 import export_case, sources as midterm_sources


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(value), ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def load_prereg() -> dict:
    return json.loads((OUT / "preregistered" / "ablation_matrix.json").read_text(encoding="utf-8"))


def cell_config(cell: dict, backend: str, joint: bool = False) -> ActionLayerConfig:
    return ActionLayerConfig(
        backend=backend,
        horizon=2,
        open_loop_horizon=2,
        state_track_w=10.0,
        velocity_track_w=0.002,
        control_effort_w=float(cell["control_effort_w"]),
        behavior_seed_w=0.2,
        reference_mode=cell["reference_mode"],
        objective_version=cell["objective_version"],
        joint_nash_validation_mode=joint,
        enable_exact_coupled_gne=backend == "admm_closed_loop",
        enable_distributed_coupled_gne=backend == "admm_closed_loop",
        coupled_gne_admm_formulation="state_control",
    )


def frame_from_decision(q: dict) -> MidtermFrame:
    return MidtermFrame(
        q["frame_id"], q["time_s"], np.array(q["input_X"]), np.array(q["input_D_red"]),
        np.array(q["input_D_blue"]), np.array(q["same_scene_mask"], dtype=bool),
        np.array(q["active_mask"], dtype=bool), q["capture_quota_left"],
        dt_s=q["dt_s"], hvt_captured=tuple(q["hvt_captured"]), config=q["config"],
    )


def strategy_params(strategy: str) -> dict:
    if strategy == "encircle":
        return {"encircle_observed_transition": True, "encircle_capture_after_blockade": True}
    return {}


def build_scene_problem(runner, local_item, cfg: ActionLayerConfig):
    key, (inp, output, blue_rules, blue_meta) = local_item
    scene = runner.scenes[key]
    problem = _build_action_problem(
        inp, output, blue_rules, RedOffenseEnv(scene.spec), scene.spec, cfg, blue_meta,
        pulse_execution=True,
    )
    problem = replace(
        problem, blue_players={}, joint_role_model=False, nash_validation_mode=False,
        safety_distance=0.0, opponent_clearance=0.0, max_range=1.0e12,
    )
    return key, problem


def independent_constrained_solve(game, config: ActionLayerConfig) -> dict:
    """Same-problem independent ball-constrained numerical solve (red-only)."""
    solver = OpenLoopNashSolver(game, config)
    n = game.control_dim()
    if n == 0:
        return {"ok": False, "reason": "no_controls"}

    def pack(seq):
        return game.pack_controls(seq)

    def unpack(vec):
        return game.unpack_controls(vec)

    def objective(vec):
        seq = game.clip_sequences(unpack(vec))
        preds = game.rollout_all(seq)
        return float(sum(solver._player_cost(cid, seq, preds) for cid in game.ids))

    x0 = np.zeros(n, dtype=float)
    caps = []
    for cid in game.ids:
        p = game.player(cid)
        cap = max(0.0, min(float(p.max_impulse), float(p.fuel)))
        caps.extend([cap] * (game.horizon * 3))
    caps = np.asarray(caps, dtype=float)

    def project(vec):
        out = vec.copy()
        width = game.horizon * 3
        for i, cid in enumerate(game.ids):
            block = out[width * i: width * (i + 1)].reshape(game.horizon, 3)
            p = game.player(cid)
            cap = max(0.0, min(float(p.max_impulse), float(p.fuel)))
            for k in range(game.horizon):
                nrm = float(np.linalg.norm(block[k]))
                if nrm > cap > 0:
                    block[k] *= cap / nrm
                elif cap <= 0:
                    block[k] = 0.0
            fuel = max(0.0, float(p.fuel))
            total = float(np.sum(np.linalg.norm(block, axis=1)))
            if total > fuel > 0:
                block *= fuel / total
            out[width * i: width * (i + 1)] = block.reshape(-1)
        return out

    # Projected gradient / L-BFGS-B on boxed coordinates, then ball projection.
    bounds = [(-c - 1e-9, c + 1e-9) for c in caps]
    result = minimize(objective, x0, method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": 200, "ftol": 1e-12})
    x = project(result.x)
    seq = game.clip_sequences(unpack(x))
    preds = game.rollout_all(seq)
    cost = float(sum(solver._player_cost(cid, seq, preds) for cid in game.ids))
    # Feasibility: impulse and fuel
    feasible = True
    fuel_fail = []
    for cid in game.ids:
        p = game.player(cid)
        cap = max(0.0, min(float(p.max_impulse), float(p.fuel)))
        for pulse in seq[cid]:
            if float(np.linalg.norm(pulse)) > cap + 1e-8:
                feasible = False
        if float(np.sum(np.linalg.norm(seq[cid], axis=1))) > float(p.fuel) + 1e-8:
            feasible = False
            fuel_fail.append(cid)
    # Local optimality probe: random feasible perturbations should not improve much
    rng = np.random.default_rng(0)
    best_gain = 0.0
    for _ in range(16):
        noise = rng.normal(0.0, 0.05, size=n)
        trial = project(x + noise)
        trial_seq = game.clip_sequences(unpack(trial))
        trial_preds = game.rollout_all(trial_seq)
        trial_cost = float(sum(solver._player_cost(cid, trial_seq, trial_preds) for cid in game.ids))
        best_gain = max(best_gain, cost - trial_cost)
    return {
        "ok": bool(result.success or feasible),
        "scipy_success": bool(result.success),
        "feasible": feasible,
        "fuel_fail_ids": fuel_fail,
        "independent_cost": cost,
        "max_improvement_from_random_feasible": best_gain,
        "controls": seq,
    }


def cost_terms(game, plan, config):
    solver = OpenLoopNashSolver(game, config)
    pred = game.rollout_all(plan)
    out = {}
    for cid in game.ids:
        p = game.player(cid)
        diff = pred[cid][1:] - game.references[cid][1:]
        pos_scale = max(500.0, 4.0 * float(game.safety_distance))
        vel_scale = max(1.0, float(p.max_impulse) / max(game.dt, 1.0))
        ctrl_scale = max(float(p.max_impulse), 1.0e-6)
        position = float(p.track_w * np.sum((diff[:, :3] / pos_scale) ** 2))
        velocity = float(game.velocity_track_w * np.sum((diff[:, 3:] / vel_scale) ** 2))
        control = float(game.control_effort_w * np.sum((plan[cid] / ctrl_scale) ** 2))
        total = float(solver._player_cost(cid, plan, pred))
        out[cid] = {
            "position": position, "velocity": velocity, "control": control,
            "total": total, "other_terms": total - (position + velocity + control),
        }
    return out


def run_extract_samples():
    from tests.extract_action_capture_samples_20261012 import main as extract_main
    import sys
    sys.argv = ["extract", "--output", str(OUT / "directional_samples")]
    extract_main()


def run_directed_math():
    prereg = load_prereg()
    results = {"cells": {}, "prereg_sha256": sha(OUT / "preregistered" / "ablation_matrix.json")}
    # Use open-loop seed101 raw decisions as physical frames (same initial states).
    for cell in prereg["ablation_cells"]:
        cell_id = cell["cell_id"]
        cell_out = {"open_loop": {}, "focus_cases": []}
        for strategy in STRATEGIES:
            raw_path = MIDTERM / "business_open_v1" / f"{strategy}_seed101" / "raw.json.gz"
            with gzip.open(raw_path, "rt", encoding="utf-8") as handle:
                raw = json.load(handle)
            sample_path = OUT / "directional_samples" / f"business_open_v1__{strategy}_seed101_samples.json"
            samples = json.loads(sample_path.read_text(encoding="utf-8"))
            sample_ids = sorted({fid for scene in samples["scenes"].values()
                                 for fid in scene["sample_frame_ids"]} | {0})
            # Cap directed set but always keep chronological policy warmup.
            sample_ids = sample_ids[:10]
            max_fid = max(sample_ids)
            runner = MidtermThreeSceneRunner(
                strategy=strategy, seed=101, strategy_parameters=strategy_params(strategy),
                config=MidtermConfig(blue_target_selection="midterm_threat_v1"),
            )
            cfg = cell_config(cell, "open_loop", joint=False)
            strategy_report = []
            sample_set = set(sample_ids)
            for fid in range(0, max_fid + 1):
                q = raw["decisions"][fid]
                runner.frame_id = q["frame_id"]
                _, local = runner.red_adapter(frame_from_decision(q))
                if fid not in sample_set:
                    continue
                for item in local.items():
                    key, problem = build_scene_problem(runner, item, cfg)
                    game = build_game_problem_from_action_input(problem, cfg)
                    game.horizon = 2
                    memory = MidtermActionMemory()
                    actions, diag = memory.command(problem, cfg, "open_loop", fid, joint=False)
                    indep = independent_constrained_solve(game, cfg)
                    planned = {cid: np.asarray(diag["joint_planned_controls"][cid]) for cid in game.ids} \
                        if diag.get("joint_planned_controls") else {cid: np.zeros((2, 3)) for cid in game.ids}
                    if diag.get("rule_takeover"):
                        planned = {cid: np.vstack((problem.rule_actions[cid], np.zeros(3))) for cid in game.ids}
                    max_du = 0.0
                    if indep.get("controls") and not diag.get("rule_takeover"):
                        for cid in game.ids:
                            max_du = max(max_du, float(np.linalg.norm(
                                planned[cid][0] - indep["controls"][cid][0])))
                    ref_diag = (problem.intent_parameters.get(next(iter(game.ids))) or {}).get(
                        "action_reference_diagnostics") or {}
                    case = {
                        "strategy": strategy, "scene": key, "frame_id": fid,
                        "rule_takeover": bool(diag.get("rule_takeover")),
                        "action_verified": bool(diag.get("action_solution_verified")),
                        "reference_source": ref_diag.get("reference_source"),
                        "waypoint_distance_m": ref_diag.get("waypoint_distance_m"),
                        "coast_offset_at_h_m": ref_diag.get("coast_offset_at_h_m"),
                        "solver_first_norms": {cid: float(np.linalg.norm(actions.get(cid, np.zeros(3))))
                                               for cid in game.ids},
                        "rule_first_norms": {cid: float(np.linalg.norm(problem.rule_actions[cid]))
                                             for cid in game.ids},
                        "cost_terms": cost_terms(game, planned, cfg),
                        "independent": {
                            "ok": indep.get("ok"), "feasible": indep.get("feasible"),
                            "scipy_success": indep.get("scipy_success"),
                            "independent_cost": indep.get("independent_cost"),
                            "max_improvement_from_random_feasible": indep.get(
                                "max_improvement_from_random_feasible"),
                            "fuel_fail_ids": indep.get("fuel_fail_ids"),
                            "max_first_pulse_diff_mps": max_du,
                        },
                        "saturated_impulse_ids": diag.get("saturated_impulse_ids", []),
                        "pulse_or_fuel_clipped_ids": diag.get("pulse_or_fuel_clipped_ids", []),
                    }
                    if strategy == "encircle" and key == "C" and fid == 0:
                        cell_out["focus_cases"].append(case)
                    strategy_report.append(case)
            cell_out["open_loop"][strategy] = strategy_report
        cases = [c for reps in cell_out["open_loop"].values() for c in reps]
        fails = [c for c in cases if (not c["independent"]["feasible"]) or (
            not c["rule_takeover"] and c["independent"]["max_first_pulse_diff_mps"] is not None
            and c["independent"]["max_first_pulse_diff_mps"] > prereg["thresholds_frozen"]["independent_action_atol_mps"]
            and c["independent"]["max_improvement_from_random_feasible"] >
            prereg["thresholds_frozen"]["independent_cost_atol"] * 10
        )]
        cell_out["summary"] = {
            "cases": len(cases),
            "rule_takeovers": sum(c["rule_takeover"] for c in cases),
            "math_failures": len(fails),
            "mean_first_to_rule_ratio": float(np.mean([
                (sum(c["solver_first_norms"].values()) / max(sum(c["rule_first_norms"].values()), 1e-12))
                for c in cases if sum(c["rule_first_norms"].values()) > 0
            ])),
            "mean_waypoint_distance_m": float(np.nanmean([
                c["waypoint_distance_m"] for c in cases if c.get("waypoint_distance_m") is not None
            ])) if any(c.get("waypoint_distance_m") is not None for c in cases) else None,
        }
        results["cells"][cell_id] = cell_out
        write_json(OUT / "directed_math" / f"{cell_id}.json", cell_out)
        print(json.dumps({"cell": cell_id, **cell_out["summary"]}))
    write_json(OUT / "directed_math" / "summary.json", results)
    return results


def run_business_case(output_dir: Path, strategy: str, seed: int, backend: str, cell: dict,
                      joint: bool = False, max_frames: int | None = None) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = cell_config(cell, backend, joint=joint)
    mid_cfg = MidtermConfig(blue_target_selection="midterm_threat_v1")
    runner = MidtermThreeSceneRunner(
        strategy=strategy, seed=seed, strategy_parameters=strategy_params(strategy), config=mid_cfg,
    )
    write_json(output_dir / "config.json", {
        "strategy": strategy, "seed": seed, "backend": backend, "joint": joint,
        "cell": cell, "solver_config": asdict(cfg), "midterm_config": asdict(mid_cfg),
    })
    snap = output_dir / "source_snapshot.zip"
    with zipfile.ZipFile(snap, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in (
            "orbital_game/red_offense/runner.py",
            "orbital_game/red_offense/midterm_action.py",
            "orbital_game/red_offense/strategy_library.py",
            "orbital_game/action_layer/types.py",
        ):
            zf.write(ROOT / rel, rel)
    group = ("joint_open" if joint and backend == "open_loop" else
             "joint_feedback" if joint else
             "open_loop" if backend == "open_loop" else "admm_closed_loop")
    limit = 6 if joint and max_frames is None else max_frames
    while runner.terminal_reason() is None and (limit is None or runner.frame_id < limit):
        runner.step(backend=backend, joint=joint, solver_config=cfg, joint_graph="complete")
        if runner.frame_id % 10 == 0 or limit is not None:
            write_json(output_dir / "progress.json", {
                "frame_id": runner.frame_id, "events": len(runner.events),
                "outcomes": {k: s.outcome for k, s in runner.scenes.items()},
            })
            print(json.dumps({
                "progress": True, "strategy": strategy, "seed": seed, "backend": backend,
                "cell": cell["cell_id"], "frame_id": runner.frame_id,
                "events": len(runner.events),
            }), flush=True)
    raw = {
        "seed": seed, "strategy": strategy, "backend": backend, "joint": joint,
        "group": group, "cell": cell, "config": asdict(mid_cfg), "solver_config": asdict(cfg),
        "dt_s": mid_cfg.dt_s, "decisions": runner.decisions, "events": runner.events,
        "scene_outcomes": {k: (s.outcome if s.done else "blue_defense_success")
                           for k, s in runner.scenes.items()},
        "scene_histories": {k: s.history for k, s in runner.scenes.items()},
        "terminal_reason": runner.terminal_reason() or ("short_segment" if limit else None),
        "frame_id": runner.frame_id, "time_s": runner.frame_id * mid_cfg.dt_s,
    }
    for d in runner.decisions:
        d.setdefault("dt_s", mid_cfg.dt_s)
        d.setdefault("config", asdict(mid_cfg))
    summary = export_case(output_dir, runner, raw, sha(snap))
    with (output_dir / "complete_state.pkl").open("wb") as handle:
        pickle.dump({"runner_events": runner.events, "summary": summary, "cell": cell}, handle)
    return summary


def summarize_captures(summary: dict) -> dict:
    events = summary.get("events") or {}
    return {
        "captured_hvt": int(events.get("hvt_captured", 0)),
        "blue_intercepts": int(events.get("blue_intercept", 0)),
        "rule_takeover_steps": int(summary.get("rule_takeover_steps", 0)),
        "pulse_clips": int(events.get("pulse_clipped", 0)),
    }


def nearest_uncaptured(folder: Path) -> float:
    metrics = json.loads((folder / "scene_metrics.json").read_text(encoding="utf-8"))
    dists = []
    for scene, payload in metrics.items():
        if payload.get("hvt_capture_time_s") is not None:
            continue
        series = payload.get("series") or []
        if series:
            dists.append(min(p["nearest_hvt_distance_m"] for p in series))
    return float(np.mean(dists)) if dists else 0.0


def fuel_used(folder: Path) -> float:
    # Sum red initial-final fuel from trajectory.csv
    path = folder / "trajectory.csv"
    if not path.exists():
        return float("nan")
    import collections
    first = {}
    last = {}
    with path.open("r", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            cid = row["craft_id"]
            if not cid.startswith("R"):
                continue
            fuel = float(row["fuel_mps"])
            if cid not in first:
                first[cid] = fuel
            last[cid] = fuel
    return float(sum(first[c] - last[c] for c in first))


def run_seed101_business(math_summary: dict):
    prereg = load_prereg()
    baseline = math_summary["cells"]["legacy_w0p5"]["summary"]
    eligible = []
    for cell in prereg["ablation_cells"]:
        cell_id = cell["cell_id"]
        summary = math_summary["cells"][cell_id]["summary"]
        # Stage candidates that are not worse on math failures / takeovers vs baseline,
        # plus always keep baseline cell for contrast (reuse old open/feedback data optionally).
        worse = (
            summary["math_failures"] > baseline["math_failures"]
            or summary["rule_takeovers"] > baseline["rule_takeovers"] + 2
        )
        if cell["reference_mode"] == "stage_target_v1" and not worse:
            eligible.append(cell)
        if cell_id == "legacy_w0p5":
            # Do not rerun full legacy seed101; point at midterm evidence.
            write_json(OUT / "seed101_business" / "legacy_w0p5_reuse.json", {
                "reused_from": "deliverables/midterm_alignment_20261003",
                "open_captured_hvt": 0, "feedback_captured_hvt": 0,
                "note": "Zero-disturbance deterministic baseline retained; not claimed as new robustness.",
            })
    write_json(OUT / "seed101_business" / "eligible_cells.json", {"eligible": eligible})
    board = []
    for cell in eligible:
        cell_id = cell["cell_id"]
        for backend, tag in (("open_loop", "open"), ("admm_closed_loop", "feedback")):
            for strategy in STRATEGIES:
                folder = OUT / "seed101_business" / cell_id / f"{tag}_{strategy}_seed101"
                if (folder / "summary.json").exists():
                    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
                else:
                    print(json.dumps({"running": cell_id, "backend": tag, "strategy": strategy}))
                    summary = run_business_case(folder, strategy, 101, backend, cell, joint=False)
                cap = summarize_captures(summary)
                board.append({
                    "cell_id": cell_id, "backend": tag, "strategy": strategy,
                    **cap,
                    "nearest_uncaptured_m": nearest_uncaptured(folder),
                    "red_fuel_used_mps": fuel_used(folder),
                    "folder": str(folder.relative_to(ROOT)).replace("\\", "/"),
                })
                write_json(OUT / "seed101_business" / "progress_board.json", board)
                print(json.dumps(board[-1]))
    write_json(OUT / "seed101_business" / "board.json", board)
    # Select among stage cells by aggregate open+feedback captures
    by_cell = {}
    for row in board:
        by_cell.setdefault(row["cell_id"], []).append(row)
    ranked = []
    for cell_id, rows in by_cell.items():
        captured = sum(r["captured_hvt"] for r in rows)
        nearest = float(np.mean([r["nearest_uncaptured_m"] for r in rows]))
        fuel = float(np.nansum([r["red_fuel_used_mps"] for r in rows]))
        takeovers = sum(r["rule_takeover_steps"] for r in rows)
        clips = sum(r["pulse_clips"] for r in rows)
        baseline_takeovers = 0
        baseline_clips = 0
        disqualified = takeovers > baseline_takeovers or clips > baseline_clips
        # Compare to midterm open/feedback 0 takeovers / 0 clips.
        ranked.append({
            "cell_id": cell_id, "captured_hvt": captured, "mean_nearest_uncaptured_m": nearest,
            "red_fuel_used_mps": fuel, "rule_takeover_steps": takeovers, "pulse_clips": clips,
            "disqualified": disqualified,
        })
    ranked.sort(key=lambda r: (
        r["disqualified"], -r["captured_hvt"], r["mean_nearest_uncaptured_m"], r["red_fuel_used_mps"]
    ))
    selection = {
        "ranked": ranked,
        "selected": None,
        "recommend_new_default": False,
        "reason": None,
    }
    if ranked and not ranked[0]["disqualified"] and ranked[0]["captured_hvt"] > 0:
        selection["selected"] = ranked[0]["cell_id"]
        selection["recommend_new_default"] = True
        selection["reason"] = "stage candidate improved capture count without added takeovers/clips"
    else:
        selection["selected"] = "legacy_w0p5"
        selection["recommend_new_default"] = False
        if not ranked:
            selection["reason"] = "no eligible stage candidate after math filter; keep legacy"
        elif ranked[0]["disqualified"]:
            selection["reason"] = "best stage candidate increased takeovers/clips; keep legacy"
        else:
            selection["reason"] = "stage candidates did not improve capture count; keep legacy and retain failures"
    write_json(OUT / "seed101_business" / "selection.json", selection)
    return selection, board


def run_full_revalidation(selection: dict):
    prereg = load_prereg()
    cell_id = selection["selected"]
    cell = next(c for c in prereg["ablation_cells"] if c["cell_id"] == cell_id)
    results = []
    if cell_id == "legacy_w0p5":
        write_json(OUT / "full_revalidation" / "reused_legacy.json", {
            "note": "Selected legacy; reopen midterm_alignment_20261003 business open/feedback 18 runs",
            "paths": {
                "open": "deliverables/midterm_alignment_20261003/business_open_v1",
                "feedback": "deliverables/midterm_alignment_20261003/business_feedback_v1",
                "rule": "deliverables/midterm_alignment_20261003/business_rule_v1",
            },
        })
        return {"reused_legacy": True, "cell_id": cell_id}
    # Rule reuse after action-equivalence on seed101
    rule_equiv = []
    for strategy in STRATEGIES:
        path = MIDTERM / "business_rule_v1" / f"{strategy}_seed101" / "raw.json.gz"
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            raw = json.load(handle)
        runner = MidtermThreeSceneRunner(
            strategy=strategy, seed=101, strategy_parameters=strategy_params(strategy),
            config=MidtermConfig(blue_target_selection="midterm_threat_v1"),
        )
        max_diff = 0.0
        for q in raw["decisions"]:
            out, _ = runner.red_adapter(frame_from_decision(q))
            max_diff = max(max_diff, float(np.max(np.abs(out.U_red - np.array(q["U_red"])))))
        rule_equiv.append({"strategy": strategy, "max_action_difference_mps": max_diff,
                           "passed": max_diff <= 1e-12})
    write_json(OUT / "full_revalidation" / "rule_action_equivalence_seed101.json", rule_equiv)
    for seed in SEEDS:
        for backend, tag in (("open_loop", "open"), ("admm_closed_loop", "feedback")):
            for strategy in STRATEGIES:
                folder = OUT / "full_revalidation" / cell_id / f"{tag}_{strategy}_seed{seed}"
                # Reuse seed101 business folder if present
                alt = OUT / "seed101_business" / cell_id / f"{tag}_{strategy}_seed101"
                if seed == 101 and (alt / "summary.json").exists():
                    summary = json.loads((alt / "summary.json").read_text(encoding="utf-8"))
                    write_json(folder / "reused_from_seed101_business.json", {"from": str(alt)})
                    if not (folder / "summary.json").exists():
                        for name in ("summary.json", "scene_metrics.json", "raw.json.gz",
                                     "events.jsonl", "trajectory.csv", "config.json"):
                            src = alt / name
                            if src.exists():
                                folder.mkdir(parents=True, exist_ok=True)
                                if src.is_file():
                                    folder.joinpath(name).write_bytes(src.read_bytes())
                elif (folder / "summary.json").exists():
                    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
                else:
                    print(json.dumps({"full": cell_id, "seed": seed, "backend": tag, "strategy": strategy}))
                    summary = run_business_case(folder, strategy, seed, backend, cell, joint=False)
                results.append({"seed": seed, "backend": tag, "strategy": strategy,
                                **summarize_captures(summary)})
                write_json(OUT / "full_revalidation" / "progress.json", results)
    write_json(OUT / "full_revalidation" / "business_18.json", results)
    return {"reused_legacy": False, "cell_id": cell_id, "business": results}


def run_joint_revalidation(selection: dict):
    prereg = load_prereg()
    cell_id = selection["selected"]
    if cell_id == "legacy_w0p5":
        write_json(OUT / "joint_revalidation" / "reused_legacy.json", {
            "note": "Legacy selected; joint 18 short segments remain midterm_alignment_20261003",
        })
        return {"reused_legacy": True}
    cell = next(c for c in prereg["ablation_cells"] if c["cell_id"] == cell_id)
    results = []
    for seed in SEEDS:
        for backend, tag in (("open_loop", "joint_open"), ("admm_closed_loop", "joint_feedback")):
            for strategy in STRATEGIES:
                folder = OUT / "joint_revalidation" / cell_id / f"{tag}_{strategy}_seed{seed}"
                if (folder / "summary.json").exists():
                    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
                else:
                    print(json.dumps({"joint": tag, "seed": seed, "strategy": strategy}))
                    # Six-cycle short segment = 6 frames
                    summary = run_business_case(
                        folder, strategy, seed, backend, cell, joint=True, max_frames=6,
                    )
                diagnostics = []
                raw_path = folder / "raw.json.gz"
                if raw_path.exists():
                    with gzip.open(raw_path, "rt", encoding="utf-8") as handle:
                        raw = json.load(handle)
                    for d in raw["decisions"]:
                        for scene_diag in (d.get("solver_diagnostics") or {}).values():
                            if scene_diag.get("replanned"):
                                diagnostics.append(scene_diag)
                results.append({
                    "seed": seed, "backend": tag, "strategy": strategy,
                    "replans": len(diagnostics),
                    "rule_takeovers": sum(1 for x in diagnostics if x.get("rule_takeover")),
                    **summarize_captures(summary),
                })
                write_json(OUT / "joint_revalidation" / "progress.json", results)
    write_json(OUT / "joint_revalidation" / "joint_18.json", {
        "actual_replan_audit_count": sum(r["replans"] for r in results),
        "runs": results,
    })
    return {"reused_legacy": False, "runs": results}


def append_worklog(text: str):
    path = ROOT / "docs" / "behavior_completion_worklog.md"
    path.write_text(path.read_text(encoding="utf-8") + "\n" + text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True,
                        choices=("extract", "math", "seed101", "full", "joint", "all"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.phase in ("extract", "all"):
        run_extract_samples()
    math_summary = None
    if args.phase in ("math", "all"):
        math_summary = run_directed_math()
    if args.phase in ("seed101", "all"):
        if math_summary is None:
            math_summary = json.loads((OUT / "directed_math" / "summary.json").read_text(encoding="utf-8"))
        selection, board = run_seed101_business(math_summary)
        print(json.dumps({"selection": selection}, ensure_ascii=False))
    if args.phase in ("full", "all"):
        selection = json.loads((OUT / "seed101_business" / "selection.json").read_text(encoding="utf-8"))
        print(json.dumps(run_full_revalidation(selection), ensure_ascii=False))
    if args.phase in ("joint", "all"):
        selection = json.loads((OUT / "seed101_business" / "selection.json").read_text(encoding="utf-8"))
        print(json.dumps(run_joint_revalidation(selection), ensure_ascii=False))


if __name__ == "__main__":
    main()
