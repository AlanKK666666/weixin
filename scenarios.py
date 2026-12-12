"""Diverse 10v10 orbital scenario generator & Song midterm adapter.

Generates arbitrary 10-Red vs 10-Blue orbital engagement scenarios across
4 tactical HVT/Defender splits without pre-labeled scene types or fixed capacities:
  - M=2 HVTs + 8 Defenders (Dual-core heavy defense)
  - M=3 HVTs + 7 Defenders (Tri-corridor asymmetric defense)
  - M=4 HVTs + 6 Defenders (Multi-cluster dispersed defense)
  - M=5 HVTs + 5 Defenders (Escorted 5-target convoy)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np


@dataclass
class Scenario10v10:
    name: str
    red_ids: list[str]
    hvt_ids: list[str]
    def_ids: list[str]
    red_pos: np.ndarray     # (10, 3) m
    red_vel: np.ndarray     # (10, 3) m/s
    red_fuel: np.ndarray    # (10,) m/s
    hvt_pos: np.ndarray     # (M, 3) m
    hvt_vel: np.ndarray     # (M, 3) m/s
    hvt_fuel: np.ndarray    # (M,) m/s
    hvt_value: np.ndarray   # (M,)
    def_pos: np.ndarray     # (10-M, 3) m
    def_vel: np.ndarray     # (10-M, 3) m/s
    def_fuel: np.ndarray    # (10-M,) m/s

    @property
    def n_red(self) -> int:
        return self.red_pos.shape[0]

    @property
    def n_hvt(self) -> int:
        return self.hvt_pos.shape[0]

    @property
    def n_def(self) -> int:
        return self.def_pos.shape[0]


def generate_10v10_scenario(
    rng: np.random.Generator,
    n_hvt: int | None = None,
    m_choices: tuple[int, ...] = (2, 3, 4, 5),
    name: str = "10v10_sim",
    n_red: int = 10,
    n_blue_total: int = 10,
) -> Scenario10v10:
    """Sample a physically diverse N-vs-N_blue orbital scenario in 3D LVLH coordinates."""
    N = int(n_red)
    M = int(rng.choice(m_choices)) if n_hvt is None else int(n_hvt)
    K = max(0, int(n_blue_total) - M)

    # 1. Sample M Blue HVTs with realistic orbital separation & mixed kinematics
    hvt_pos = np.zeros((M, 3), dtype=np.float64)
    hvt_vel = np.zeros((M, 3), dtype=np.float64)
    hvt_fuel = rng.uniform(12.0, 45.0, size=M)
    hvt_value = rng.uniform(0.85, 1.40, size=M)

    for j in range(M):
        for _ in range(40):
            cand = np.array([
                rng.uniform(-1400.0, 1400.0),
                rng.uniform(-3800.0, 1800.0),
                rng.uniform(-1000.0, 1000.0),
            ])
            if j == 0 or np.min(np.linalg.norm(hvt_pos[:j] - cand, axis=-1)) > 950.0:
                hvt_pos[j] = cand
                break
        else:
            hvt_pos[j] = cand

        mode = rng.choice(["quasi_hold", "orbital_drift", "high_evasion"])
        if mode == "quasi_hold":
            hvt_vel[j] = rng.normal(0.0, 0.12, size=3)
        elif mode == "orbital_drift":
            hvt_vel[j] = np.array([rng.uniform(-0.35, 0.35), rng.uniform(-0.9, 0.9), rng.uniform(-0.3, 0.3)])
        else:
            hvt_vel[j] = np.array([rng.uniform(-0.55, 0.55), rng.uniform(-1.6, 1.6), rng.uniform(-0.45, 0.45)])

    # 2. Sample K = 10-M Blue Defenders clustered around HVTs with asymmetric density
    def_pos = np.zeros((K, 3), dtype=np.float64)
    def_vel = np.zeros((K, 3), dtype=np.float64)
    def_fuel = rng.uniform(15.0, 40.0, size=K)
    if K > 0:
        probs = rng.dirichlet(np.ones(M) * 1.2)
        hosts = rng.choice(M, size=K, p=probs)
        for k in range(K):
            hj = hosts[k]
            vec = rng.normal(0.0, 1.0, size=3)
            vec /= max(np.linalg.norm(vec), 1e-6)
            def_pos[k] = hvt_pos[hj] + vec * rng.uniform(160.0, 580.0)
            def_vel[k] = hvt_vel[hj] + rng.normal(0.0, 0.22, size=3)

    # 3. Sample 10 Red attacking satellites in 1..4 orbital approach waves/clusters
    red_pos = np.zeros((N, 3), dtype=np.float64)
    red_vel = np.zeros((N, 3), dtype=np.float64)
    red_fuel = rng.uniform(14.0, 38.0, size=N)

    n_waves = int(rng.integers(1, 5))
    wave_centers = np.zeros((n_waves, 3), dtype=np.float64)
    for w in range(n_waves):
        anchor_hvt = hvt_pos[rng.integers(0, M)]
        direction = rng.normal(0.0, 1.0, size=3)
        direction[1] += rng.choice([-1.6, 1.6])
        direction /= max(np.linalg.norm(direction), 1e-6)
        wave_centers[w] = anchor_hvt + direction * rng.uniform(1400.0, 3600.0)

    for i in range(N):
        w = i % n_waves
        red_pos[i] = wave_centers[w] + rng.normal(0.0, [240.0, 400.0, 200.0])
        tgt = hvt_pos[rng.integers(0, M)]
        los = tgt - red_pos[i]
        los_u = los / max(np.linalg.norm(los), 1e-6)
        red_vel[i] = los_u * rng.uniform(-0.35, 1.1) + rng.normal(0.0, 0.25, size=3)

    return Scenario10v10(
        name=name,
        red_ids=[f"R{i+1:02d}" for i in range(N)],
        hvt_ids=[f"H{j+1:02d}" for j in range(M)],
        def_ids=[f"B{k+1:02d}" for k in range(K)],
        red_pos=red_pos,
        red_vel=red_vel,
        red_fuel=red_fuel,
        hvt_pos=hvt_pos,
        hvt_vel=hvt_vel,
        hvt_fuel=hvt_fuel,
        hvt_value=hvt_value,
        def_pos=def_pos,
        def_vel=def_vel,
        def_fuel=def_fuel,
    )


def load_song_10v10(
    scenario_dir: str | Path,
    separate_subscenes: bool = False,
) -> Scenario10v10:
    """Load the 3 Song midterm JSON files into a single 10v10 Scenario10v10.

    If separate_subscenes=True, offsets sub-scene A/B/C along radial/cross-track
    corridors ([-1800, 0, +1800] m in x) to place the three local-frame scenes
    into a non-overlapping global LVLH theater for realistic 10v10 evaluation.
    """
    sdir = Path(scenario_dir)
    files = [
        ("three_scene_a_confront_4v3.json", "H01", np.array([-1800.0, 0.0, 0.0])),
        ("three_scene_b_nominal_hold_3v2.json", "H02", np.array([0.0, 0.0, 0.0])),
        ("three_scene_c_pursuit_escape_3v2.json", "H03", np.array([1800.0, 0.0, 0.0])),
    ]

    red_ids, red_pos, red_vel, red_fuel = [], [], [], []
    hvt_ids, hvt_pos, hvt_vel, hvt_fuel = [], [], [], []
    def_ids, def_pos, def_vel, def_fuel = [], [], [], []
    r_cnt, b_cnt = 1, 1

    for fname, hid, offset in files:
        off = offset if separate_subscenes else np.zeros(3)
        data = json.loads((sdir / fname).read_text(encoding="utf-8"))
        roles = data["roles"]
        for rc in roles["attackers"]:
            red_ids.append(f"R{r_cnt:02d}")
            r_cnt += 1
            red_pos.append(np.asarray(rc["position"], float) + off)
            red_vel.append(rc["velocity"])
            red_fuel.append(float(rc.get("fuel", 25.0)))
        hc = roles["hvt"]
        hvt_ids.append(hid)
        hvt_pos.append(np.asarray(hc["position"], float) + off)
        hvt_vel.append(hc["velocity"])
        hvt_fuel.append(float(hc.get("fuel", 25.0)))
        for dc in roles["defenders"]:
            def_ids.append(f"B{b_cnt:02d}")
            b_cnt += 1
            def_pos.append(np.asarray(dc["position"], float) + off)
            def_vel.append(dc["velocity"])
            def_fuel.append(float(dc.get("fuel", 25.0)))

    tag = "song_10v10_global_theater" if separate_subscenes else "song_10v10_raw_stacked"
    return Scenario10v10(
        name=tag,
        red_ids=red_ids,
        hvt_ids=hvt_ids,
        def_ids=def_ids,
        red_pos=np.asarray(red_pos, dtype=np.float64),
        red_vel=np.asarray(red_vel, dtype=np.float64),
        red_fuel=np.asarray(red_fuel, dtype=np.float64),
        hvt_pos=np.asarray(hvt_pos, dtype=np.float64),
        hvt_vel=np.asarray(hvt_vel, dtype=np.float64),
        hvt_fuel=np.asarray(hvt_fuel, dtype=np.float64),
        hvt_value=np.ones(len(hvt_ids), dtype=np.float64),
        def_pos=np.asarray(def_pos, dtype=np.float64),
        def_vel=np.asarray(def_vel, dtype=np.float64),
        def_fuel=np.asarray(def_fuel, dtype=np.float64),
    )


def export_public_frame_json(scenario: Scenario10v10, assignment: np.ndarray) -> dict:
    """Export 10v10 grouping in the downstream public-frame schema (scene_code & A_group)."""
    N, M = scenario.n_red, scenario.n_hvt
    a_group = np.zeros((N, M), dtype=int)
    scene_code = []
    groups = {hid: [] for hid in scenario.hvt_ids}
    for i, j in enumerate(assignment):
        j_int = int(j)
        a_group[i, j_int] = 1
        scene_code.append(j_int + 1)
        groups[scenario.hvt_ids[j_int]].append(scenario.red_ids[i])
    return {
        "schema_version": "1.0",
        "scenario_name": scenario.name,
        "red_ids": scenario.red_ids,
        "target_ids": scenario.hvt_ids,
        "scene_code": scene_code,
        "A_group": a_group.tolist(),
        "groups": groups,
    }
