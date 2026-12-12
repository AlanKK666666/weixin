"""分组算法测试（纯 assert，不依赖 pytest，同时兼容 pytest 收集）。

运行方式（在项目根目录，即 uav_task_allocation 目录内）：
    python red_satellite_grouping/tests/test_grouping.py
说明：本机 Anaconda 环境缺少标准库 difflib，pytest/unittest 无法导入，
所以测试写成可直接运行的脚本。
"""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

# 允许直接 python 运行本文件：把项目根目录加入 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from red_satellite_grouping import (  # noqa: E402
    AuctionConfig, BlueTarget, ClohessyWiltshireModel, DynamicsConfig, RedSatellite,
    build_sample_scenario, generate_grouping, load_input, perturb_scenario,
    result_to_dict, run_auction, save_input,
)
from red_satellite_grouping.grouping import GroupingConfig  # noqa: E402
from red_satellite_grouping.scenario import EXPECTED_PARTITION  # noqa: E402

CAPS = {"A": 4, "B": 3, "C": 3}


def _base():
    sc, cfg = build_sample_scenario(), GroupingConfig()
    return sc, cfg, generate_grouping(sc.reds, sc.targets, sc.scenes, cfg)


def _assert_valid(res, scenario) -> None:
    for sid, cap in CAPS.items():
        assert len(res.partition[sid]) == cap, f"场景{sid}人数不对"
    all_ids = [i for ids in res.partition.values() for i in ids]
    assert sorted(all_ids) == sorted(r.sat_id for r in scenario.reds), "红星必须恰好出现一次"


def test_capacity_and_uniqueness() -> None:
    sc, _, res = _base()
    _assert_valid(res, sc)


def test_auction_converges() -> None:
    _, _, res = _base()
    for topology in ("full", "ring"):
        out = run_auction(res.utility, [4, 3, 3], AuctionConfig(topology=topology))
        assert out.converged, f"{topology} 拓扑未收敛"
        assert [len(p) for p in out.partition] == [4, 3, 3]


def test_coalition_game_not_worse() -> None:
    _, _, res = _base()
    assert res.coalition.converged
    assert res.potential_final >= res.potential_auction - 1e-9
    trace = res.coalition.potential_trace
    assert all(b > a for a, b in zip(trace, trace[1:])), "每次交换 Φ 必须严格上升"


def test_expected_partition() -> None:
    _, _, res = _base()
    assert res.partition == EXPECTED_PARTITION, res.partition


def test_not_worse_than_greedy() -> None:
    _, _, res = _base()
    assert res.comparison.gap_to_optimal >= -1e-9
    assert res.potential_final >= res.comparison.greedy_potential - 1e-9


def test_cw_transfer_reaches_target() -> None:
    model = ClohessyWiltshireModel(DynamicsConfig())
    red = RedSatellite("R", (-2000.0, -40000.0, 500.0), (0.0, 10.0, 0.0), 80.0)
    tgt = BlueTarget("H", (1000.0, 0.0, 0.0), (0.0, 0.0, 0.0), 50.0, "hold")
    v0 = model.transfer_velocity(red, tgt, 2000.0)
    final = model.propagate(np.concatenate([np.asarray(red.position), v0]), 2000.0)
    assert np.allclose(final[:3], tgt.position, atol=1e-3)


def test_infeasible_when_budget_too_small() -> None:
    model = ClohessyWiltshireModel(DynamicsConfig())
    red = RedSatellite("R", (0.0, -90000.0, 0.0), (0.0, 0.0, 0.0), 0.5)
    tgt = BlueTarget("H", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 10.0, "hold")
    t, dv = model.min_time_cost(red, tgt)
    assert np.isinf(t) and np.isinf(dv)


def test_seed_stability() -> None:
    """20 个扰动种子：必须无异常且满足约束；与期望分组一致的比例只打印。"""
    sc, cfg, _ = _base()
    fast = replace(cfg, run_baselines=False)
    matched = 0
    for seed in range(20):
        s = perturb_scenario(sc, seed)
        res = generate_grouping(s.reds, s.targets, s.scenes, fast)
        _assert_valid(res, s)
        assert res.potential_final >= res.potential_auction - 1e-9
        matched += res.partition == EXPECTED_PARTITION
    print(f"  20 个扰动种子中与期望分组一致：{matched}/20")


def test_json_roundtrip() -> None:
    sc, cfg, res = _base()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.json"
        save_input(path, sc, cfg)
        sc2, cfg2 = load_input(path)
    assert sc2 == sc and cfg2 == cfg
    data = json.loads(json.dumps(result_to_dict(res), ensure_ascii=False))
    assert data["scene_A"] == res.partition["A"]


# ----------------------------------------------------------------------
# 以下测试使用宋同学场景文件中的初始状态（需要项目根目录下存在其文件夹）
# ----------------------------------------------------------------------
def _song():
    from red_satellite_grouping.song_adapter import (
        default_scenario_dir, load_song_scenarios, song_grouping_config,
    )
    if not default_scenario_dir().exists():
        return None
    return load_song_scenarios, song_grouping_config()


def test_song_nominal_matches_fixed_groups() -> None:
    song = _song()
    if song is None:
        print("  跳过：未找到宋同学场景文件")
        return
    from red_satellite_grouping.song_adapter import SONG_FIXED_GROUPS
    pool = song[0]()
    sc = pool.scenario
    res = generate_grouping(sc.reds, sc.targets, sc.scenes, song[1])
    assert res.partition == SONG_FIXED_GROUPS, res.partition
    assert res.comparison.gap_to_optimal >= -1e-9 and res.comparison.same_as_optimal


def test_song_order_invariance() -> None:
    """打乱红星编号与状态的对应关系后，每组仍应由同一场景的红星组成。"""
    song = _song()
    if song is None:
        return
    from red_satellite_grouping.song_adapter import origin_partition
    rng = np.random.default_rng(0)
    fast = replace(song[1], run_baselines=False)
    for _ in range(10):
        pool = song[0](order=[int(i) for i in rng.permutation(10)])
        sc = pool.scenario
        res = generate_grouping(sc.reds, sc.targets, sc.scenes, fast)
        for sid, origins in origin_partition(pool, res).items():
            assert set(origins) == {sid}, (sid, origins)


def test_song_frame_interface() -> None:
    song = _song()
    if song is None:
        return
    from red_satellite_grouping.song_adapter import to_frame_interface
    sc = song[0]().scenario
    res = generate_grouping(sc.reds, sc.targets, sc.scenes, replace(song[1], run_baselines=False))
    out = to_frame_interface(res)
    assert out["scene_code"] == [1, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    a = np.array(out["A_group"])
    assert a.shape == (10, 3) and (a.sum(axis=1) == 1).all() and list(a.sum(axis=0)) == [4, 3, 3]


def main() -> int:
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"通过  {name}")
        except Exception as exc:  # noqa: BLE001 - 汇总打印所有失败
            failed += 1
            print(f"失败  {name}: {type(exc).__name__}: {exc}")
    print(f"\n共 {len(tests)} 项，失败 {failed} 项")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
