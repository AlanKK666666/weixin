"""Frozen midterm matrix; fresh destinations, complete-state checkpoints."""
import argparse
import csv
import gzip
import hashlib
import json
import pickle
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from orbital_game.action_layer.types import ActionLayerConfig
from orbital_game.red_offense.midterm_integration import (
    ALL_IDS, SCENE_IDS, MidtermConfig, MidtermThreeSceneRunner,
)
from orbital_game.red_offense.runner import _jsonable

ROOT = Path(__file__).resolve().parents[2]
STRATEGIES = ('single_target_focus', 'decoy_induction', 'encircle')
SEEDS = (101, 211, 307)


def write_json(path, value):
    path.write_text(json.dumps(_jsonable(value), ensure_ascii=False, indent=2,
                               allow_nan=False), encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    return {p.relative_to(ROOT).as_posix(): sha(p)
            for p in sorted((ROOT / 'orbital_game').rglob('*'))
            if p.suffix in ('.py', '.json') and '__pycache__' not in p.parts}


def solver_config(backend, joint):
    return ActionLayerConfig(backend=backend, horizon=2, open_loop_horizon=2,
        control_effort_w=.5, joint_nash_validation_mode=joint,
        enable_exact_coupled_gne=backend == 'admm_closed_loop',
        enable_distributed_coupled_gne=backend == 'admm_closed_loop',
        coupled_gne_admm_formulation='state_control')


def export_case(folder, runner, raw, source_hash):
    with gzip.open(folder / 'raw.json.gz', 'wt', encoding='utf-8') as stream:
        json.dump(_jsonable(raw), stream, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    with (folder / 'events.jsonl').open('w', encoding='utf-8') as stream:
        for e in runner.events:
            stream.write(json.dumps(_jsonable(e), ensure_ascii=False, allow_nan=False) + '\n')
    with (folder / 'trajectory.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['frame_id', 'time_s', 'scene', 'craft_id', 'x_m', 'y_m', 'z_m',
                         'vx_mps', 'vy_mps', 'vz_mps', 'fuel_mps', 'status'])
        for key, scene in runner.scenes.items():
            for state in scene.history:
                for cid, c in state['spacecraft'].items():
                    writer.writerow([state['step'], state['time'], key, cid,
                                     *c['pos'], *c['vel'], c['fuel'], c['status']])
    if runner.decisions:
        np.savez_compressed(folder / 'matrices.npz',
            **{name: np.array([d[name] for d in runner.decisions]) for name in
               ('input_X', 'input_D_red', 'input_D_blue', 'U_red', 'A_red',
                'active_mask', 'same_scene_mask')})
    metrics = {}
    for key, scene in runner.scenes.items():
        red, blue, hvt = SCENE_IDS[key]
        h0 = scene.history[0]['spacecraft'][hvt]
        series = []
        previous_distance = None
        for state in scene.history:
            craft = state['spacecraft']
            hp = np.asarray(craft[hvt]['pos'])
            min_d = min(np.linalg.norm(np.asarray(craft[c]['pos']) - hp) for c in red)
            closure = None if previous_distance is None else (previous_distance - min_d) / runner.config.dt_s
            previous_distance = min_d
            formation_error = np.mean([np.linalg.norm(
                (np.asarray(craft[b]['pos']) - hp)
                - (np.asarray(scene.history[0]['spacecraft'][b]['pos']) - np.asarray(h0['pos']))) for b in blue])
            series.append({'time_s': state['time'], 'nearest_hvt_distance_m': min_d,
                'formation_offset_error_m': formation_error, 'hvt_orbit_offset_m': np.linalg.norm(hp),
                'red_corridor_lateral_offset_m': np.mean([np.linalg.norm(np.asarray(craft[c]['pos'])[1:]) for c in red]),
                'hvt_fuel_mps': craft[hvt]['fuel'], 'closure_rate_mps': closure,
                'effective_red_count': sum(craft[c]['status'] == 'active' for c in red),
                'blue_fuel_used_mps': sum(scene.history[0]['spacecraft'][b]['fuel'] - craft[b]['fuel'] for b in blue)})
        metrics[key] = {'series': series, 'intercept_count': sum(e['type'] == 'blue_intercept' and e['scene'] == key for e in runner.events),
            'hvt_capture_time_s': next((e['time_s'] for e in runner.events
                                      if e['type'] == 'hvt_captured' and e['scene'] == key), None)}
    write_json(folder / 'scene_metrics.json', metrics)
    diagnostics = [d for step in runner.decisions for d in step['solver_diagnostics'].values()]
    summary = {'strategy': runner.strategy, 'seed': runner.seed, 'frames': runner.frame_id,
        'time_s': runner.frame_id * runner.config.dt_s, 'source_snapshot_sha256': source_hash,
        'scene_outcomes': raw.get('scene_outcomes', {k: s.outcome for k, s in runner.scenes.items()}),
        'terminal_reason': runner.terminal_reason(), 'solver_calls': sum(d.get('replanned', False) for d in diagnostics),
        'action_verified_steps': sum(d.get('action_solution_verified', False) for d in diagnostics),
        'rule_takeover_steps': sum(d.get('rule_takeover', False) for d in diagnostics),
        'execution_certified_steps': sum(d.get('optimality_certificate_applies_to_executed', False) for d in diagnostics),
        'events': {name: sum(e['type'] == name for e in runner.events)
                   for name in ('hvt_captured', 'blue_intercept', 'fuel_depleted', 'pulse_clipped')},
        'raw_sha256': sha(folder / 'raw.json.gz')}
    write_json(folder / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--blue-target-selection', choices=('legacy_round_robin', 'midterm_threat_v1'),
                        default='legacy_round_robin')
    parser.add_argument('--group', choices=('rule', 'open_loop', 'admm_closed_loop', 'joint_open', 'joint_feedback'), required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError('output must stay within the project')
    output.mkdir(parents=True, exist_ok=False)
    joint = args.group.startswith('joint_')
    backend = ('open_loop' if args.group == 'joint_open' else 'admm_closed_loop'
               if args.group == 'joint_feedback' else args.group)
    config, cfg = MidtermConfig(blue_target_selection=args.blue_target_selection), solver_config(backend, joint)
    fingerprints = sources()
    pre = {'group': args.group, 'strategies': STRATEGIES, 'seeds': SEEDS,
           'strategy_parameters': {'encircle': {'encircle_observed_transition': True,
                                                'encircle_capture_after_blockade': True}},
           'midterm_config': asdict(config), 'solver_config': asdict(cfg),
           'joint_short_segment_cycles': 6 if joint else None,
           'scope': 'finite horizon numerical validation; capture is not a Nash certificate',
           'thresholds': {'propagation_abs_m': 1e-8, 'fuel_abs_mps': 1e-9,
                          'public_command_abs_mps': 1e-12},
           'solver_thresholds': 'unchanged ActionLayerConfig defaults',
           'failure_policy': 'retain all failures and rule takeovers; no result-driven threshold changes'}
    write_json(output / 'preregistered.json', pre)
    write_json(output / 'source_hashes.json', fingerprints)
    with zipfile.ZipFile(output / 'source_snapshot.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for relative in fingerprints:
            archive.write(ROOT / relative, relative)
        archive.write(output / 'preregistered.json', 'preregistered.json')
    source_hash = sha(output / 'source_snapshot.zip')
    completed = []
    for strategy in STRATEGIES:
        for seed in SEEDS:
            if sources() != fingerprints:
                raise RuntimeError('source changed; refuse to mix versions')
            folder = output / f'{strategy}_seed{seed}'
            folder.mkdir()
            r = MidtermThreeSceneRunner(strategy=strategy, seed=seed, config=config,
                strategy_parameters=pre['strategy_parameters'].get(strategy, {}))
            while r.terminal_reason() is None and (not joint or r.frame_id < 6):
                r.step(backend=backend, joint=joint, solver_config=cfg, joint_graph='complete')
                write_json(output / 'progress.json', {'case': folder.name, 'frame_id': r.frame_id,
                     'time_s': r.frame_id * config.dt_s, 'completed_runs': len(completed), 'total_runs': 9})
                if r.frame_id % 20 == 0 or joint:
                    # Includes physical truth, events, policy phase and solver cache.
                    with (folder / 'complete_state.pkl').open('wb') as stream:
                        pickle.dump({'runner': r, 'config': cfg, 'source_hashes': fingerprints}, stream)
            raw = r.run(backend=backend, joint=joint, solver_config=cfg, joint_graph='complete') if not joint else {
                'seed': seed, 'strategy': strategy, 'backend': backend, 'joint': True,
                'decisions': r.decisions, 'events': r.events,
                'scene_histories': {k: s.history for k, s in r.scenes.items()}}
            raw['solver_config'] = asdict(cfg)
            raw['source_snapshot_sha256'] = source_hash
            completed.append(export_case(folder, r, raw, source_hash))
            write_json(output / 'manifest.json', {'completed_runs': len(completed),
                'total_runs': 9, 'cases': completed, 'source_snapshot_sha256': source_hash})
            print(json.dumps({k: completed[-1][k] for k in ('strategy', 'seed', 'frames',
                  'scene_outcomes', 'rule_takeover_steps', 'events')}, ensure_ascii=False), flush=True)
    write_json(output / 'status.json', {'state': 'complete', 'runs': len(completed),
                'scene_instances': len(completed) * 3, 'joint': joint})


if __name__ == '__main__':
    main()
