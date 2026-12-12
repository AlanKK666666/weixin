"""JSON 输入/输出。

输入 JSON 字段：meta / reds / targets / scenes / defenders / config
输出 JSON：{"scene_A": ["R01", ...], ..., "details": {...}}
字段含义见 docs/算法公式与逻辑流程.md 的"输入输出数据格式"。
坐标系、单位、燃料表示均待与宋思远确认，因此 meta 字段显式写在文件里。
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .auction import AuctionConfig
from .coalition_game import CoalitionConfig
from .dynamics import DynamicsConfig
from .grouping import GroupingConfig, GroupingResult
from .models import BlueDefender, BlueTarget, RedSatellite, SceneSpec, Scenario
from .preference import PreferenceConfig

FRAME_INFO = {
    "frame": "LVLH 相对运动坐标系（x 径向, y 沿迹, z 法向）",
    "position_unit": "m",
    "velocity_unit": "m/s",
    "fuel_unit": "m/s（可用速度增量 Δv 预算）",
    "note": "示例假设值，联调时替换；坐标系/单位/燃料表示待与宋思远确认",
}


def config_to_dict(config: GroupingConfig) -> dict[str, Any]:
    return asdict(config)


def config_from_dict(data: dict[str, Any]) -> GroupingConfig:
    return GroupingConfig(
        dynamics=DynamicsConfig(**data.get("dynamics", {})),
        preference=PreferenceConfig(**data.get("preference", {})),
        auction=AuctionConfig(**data.get("auction", {})),
        coalition=CoalitionConfig(**data.get("coalition", {})),
        run_baselines=data.get("run_baselines", True),
    )


def scenario_to_dict(scenario: Scenario, config: GroupingConfig | None = None) -> dict[str, Any]:
    return {
        "meta": FRAME_INFO,
        "reds": [
            {"sat_id": r.sat_id, "position": list(r.position),
             "velocity": list(r.velocity), "fuel_dv": r.fuel_dv}
            for r in scenario.reds
        ],
        "targets": [
            {"target_id": t.target_id, "position": list(t.position),
             "velocity": list(t.velocity), "fuel_dv": t.fuel_dv, "kind": t.kind}
            for t in scenario.targets
        ],
        "scenes": [asdict(s) for s in scenario.scenes],
        "defenders": [
            {"defender_id": d.defender_id, "scene_id": d.scene_id, "position": list(d.position)}
            for d in scenario.defenders
        ],
        "config": config_to_dict(config or GroupingConfig()),
    }


def scenario_from_dict(data: dict[str, Any]) -> tuple[Scenario, GroupingConfig]:
    reds = tuple(
        RedSatellite(r["sat_id"], tuple(r["position"]), tuple(r["velocity"]), r["fuel_dv"])
        for r in data["reds"]
    )
    targets = tuple(
        BlueTarget(t["target_id"], tuple(t["position"]), tuple(t["velocity"]),
                   t["fuel_dv"], t.get("kind", "hold"))
        for t in data["targets"]
    )
    scenes = tuple(SceneSpec(**s) for s in data["scenes"])
    defenders = tuple(
        BlueDefender(d["defender_id"], d["scene_id"], tuple(d["position"]))
        for d in data.get("defenders", [])
    )
    return Scenario(reds, targets, scenes, defenders), config_from_dict(data.get("config", {}))


def save_input(path: str | Path, scenario: Scenario, config: GroupingConfig | None = None) -> None:
    Path(path).write_text(
        json.dumps(scenario_to_dict(scenario, config), ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_input(path: str | Path) -> tuple[Scenario, GroupingConfig]:
    return scenario_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ----------------------------------------------------------------------
# 输出
# ----------------------------------------------------------------------
def _finite(x: float) -> float | None:
    """JSON 不支持 inf/nan，不可行的代价输出为 null。"""
    return float(x) if math.isfinite(x) else None


def _matrix(a: np.ndarray) -> list[list[float | None]]:
    return [[_finite(v) for v in row] for row in a]


def result_to_dict(result: GroupingResult) -> dict[str, Any]:
    out: dict[str, Any] = {f"scene_{sid}": ids for sid, ids in result.partition.items()}
    comp = result.comparison
    out["details"] = {
        "red_ids": result.red_ids,
        "scene_ids": result.scene_ids,
        "utility": _matrix(result.utility),
        "match_degree": _matrix(result.match),
        "arrival_time_s": _matrix(result.arrival_time),
        "delta_v_mps": _matrix(result.delta_v),
        "auction": {
            "topology": result.auction.topology,
            "converged": result.auction.converged,
            "n_rounds": len(result.auction.rounds),
            "partition": result.auction_partition,
            "potential": result.potential_auction,
            "assigned_per_round": [r.n_assigned for r in result.auction.rounds],
            "disagreements_per_round": [r.n_disagreements for r in result.auction.rounds],
        },
        "coalition_game": {
            "converged": result.coalition.converged,
            "n_swaps": len(result.coalition.swaps),
            "potential_trace": result.coalition.potential_trace,
            "swaps": [
                {"iteration": s.iteration, "red_a": result.red_ids[s.agent_a],
                 "red_b": result.red_ids[s.agent_b], "scene_a": result.scene_ids[s.scene_a],
                 "scene_b": result.scene_ids[s.scene_b], "potential": s.potential}
                for s in result.coalition.swaps
            ],
            "potential_final": result.potential_final,
        },
        "comparison": None if comp is None else {
            "n_partitions": comp.n_partitions,
            "optimal_partition": comp.optimal_partition,
            "optimal_potential": comp.optimal_potential,
            "greedy_partition": comp.greedy_partition,
            "greedy_potential": comp.greedy_potential,
            "gap_to_optimal": comp.gap_to_optimal,
            "greedy_gap": comp.greedy_gap,
            "same_as_optimal": comp.same_as_optimal,
        },
    }
    return out


def save_result(path: str | Path, result: GroupingResult) -> None:
    Path(path).write_text(
        json.dumps(result_to_dict(result), ensure_ascii=False, indent=2), encoding="utf-8"
    )
