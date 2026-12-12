"""Seed101 x 3 strategies x {open, repaired feedback} with disturbance_dv_sigma_mps=0.001."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zipfile
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
OUT = ROOT / "deliverables" / "disturbed_feedback_compare_20261014" / "seed101_business"

import run_action_capture_repair_20261012 as r12  # noqa: E402
from orbital_game.red_offense.midterm_integration import MidtermConfig  # noqa: E402

SIGMA = 0.001
CELL_OPEN = {
    "cell_id": "stage_tgo_qv_floor_w0p05_disturbed",
    "reference_mode": "stage_target_v1",
    "objective_version": "stage_tgo_qv_floor_v1",
    "control_effort_w": 0.05,
}
CELL_FB = {
    **CELL_OPEN,
    "cell_id": "stage_tgo_qv_floor_w0p05_disturbed_red_exact_v1",
    "red_feedback_execution": "unified_local_exact_v1",
}
SOURCES = (
    "orbital_game/action_layer/red_feedback_policy.py",
    "orbital_game/red_offense/midterm_action.py",
    "orbital_game/red_offense/midterm_integration.py",
    "orbital_game/action_layer/types.py",
    "orbital_game/action_layer/tgo_velocity_scale.py",
)

_base_cell_config = r12.cell_config
_base_run = r12.run_business_case


def _cell_config(cell, backend, joint=False):
    cfg = _base_cell_config(cell, backend, joint)
    return replace(cfg, red_feedback_execution=cell.get("red_feedback_execution", "legacy_v1"))


def run_business_case(output_dir, strategy, seed, backend, cell, joint=False, max_frames=None):
    """Same as r12.run_business_case but with disturbed MidtermConfig; records wall time."""
    from orbital_game.red_offense.midterm_integration import MidtermThreeSceneRunner
    import pickle
    import zipfile as zfmod

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = r12.cell_config(cell, backend, joint=joint)
    mid = MidtermConfig(
        blue_target_selection="midterm_threat_v1",
        disturbance_dv_sigma_mps=SIGMA,
    )
    runner = MidtermThreeSceneRunner(
        strategy=strategy, seed=seed,
        strategy_parameters=r12.strategy_params(strategy), config=mid,
    )
    r12.write_json(output_dir / "config.json", {
        "strategy": strategy, "seed": seed, "backend": backend, "joint": joint,
        "cell": cell, "solver_config": asdict(cfg), "midterm_config": asdict(mid),
        "engineering_note": "disturbance_dv_sigma_mps is an engineering test condition, not a contract requirement",
    })
    t0 = time.perf_counter()
    limit = 6 if joint and max_frames is None else max_frames
    while runner.terminal_reason() is None and (limit is None or runner.frame_id < limit):
        runner.step(backend=backend, joint=joint, solver_config=cfg, joint_graph="complete")
        if runner.frame_id % 10 == 0 or limit is not None:
            r12.write_json(output_dir / "progress.json", {
                "frame_id": runner.frame_id, "events": len(runner.events),
                "outcomes": {k: s.outcome for k, s in runner.scenes.items()},
            })
            print(json.dumps({
                "progress": True, "strategy": strategy, "seed": seed, "backend": backend,
                "cell": cell["cell_id"], "frame_id": runner.frame_id,
                "events": len(runner.events),
            }), flush=True)
    wall_s = time.perf_counter() - t0
    group = ("open_loop" if backend == "open_loop" else "admm_closed_loop")
    raw = {
        "seed": seed, "strategy": strategy, "backend": backend, "joint": joint,
        "group": group, "cell": cell, "config": asdict(mid), "solver_config": asdict(cfg),
        "dt_s": mid.dt_s, "decisions": runner.decisions, "events": runner.events,
        "scene_outcomes": {k: (s.outcome if s.done else "blue_defense_success")
                           for k, s in runner.scenes.items()},
        "scene_histories": {k: s.history for k, s in runner.scenes.items()},
        "terminal_reason": runner.terminal_reason() or ("short_segment" if limit else None),
        "frame_id": runner.frame_id, "time_s": runner.frame_id * mid.dt_s,
        "wall_clock_s": wall_s,
        "disturbance_dv_sigma_mps": SIGMA,
    }
    for d in runner.decisions:
        d.setdefault("dt_s", mid.dt_s)
        d.setdefault("config", asdict(mid))
    snap = output_dir / "source_snapshot.zip"
    with zfmod.ZipFile(snap, "w", compression=zfmod.ZIP_DEFLATED) as zf:
        for rel in SOURCES:
            zf.write(ROOT / rel, rel)
    summary = r12.export_case(output_dir, runner, raw, r12.sha(snap))
    summary["wall_clock_s"] = wall_s
    r12.write_json(output_dir / "summary.json", summary)
    with (output_dir / "complete_state.pkl").open("wb") as handle:
        pickle.dump({"runner_events": runner.events, "summary": summary, "cell": cell,
                     "wall_clock_s": wall_s}, handle)
    return summary


r12.cell_config = _cell_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("open", "feedback"), required=True)
    ap.add_argument("--strategy", choices=list(r12.STRATEGIES), required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    backend = "open_loop" if args.backend == "open" else "admm_closed_loop"
    cell = CELL_OPEN if args.backend == "open" else CELL_FB
    tag = f"{args.backend}_{args.strategy}"
    hashes = {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in SOURCES}
    (OUT / f"source_hashes_{tag}.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    with zipfile.ZipFile(OUT / f"source_snapshot_{tag}.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in SOURCES:
            zf.write(ROOT / rel, rel)
    folder = OUT / f"{args.backend}_{args.strategy}_seed101"
    if (folder / "summary.json").exists():
        print(json.dumps({"skip": tag}), flush=True)
        return
    run_business_case(folder, args.strategy, 101, backend, cell, joint=False)
    print(json.dumps({"done": tag}), flush=True)


if __name__ == "__main__":
    main()
