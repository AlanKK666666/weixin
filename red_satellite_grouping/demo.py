"""命令行入口：python -m red_satellite_grouping.demo

流程：构造示例数据 -> 写出 sample_input.json -> 读回 -> 分组 -> 打印 -> 出图 -> 导出 JSON。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .auction import AuctionConfig, run_auction
from .dynamics import ClohessyWiltshireModel
from .grouping import GroupingResult, generate_grouping
from .io_schema import load_input, save_input, save_result
from .scenario import EXPECTED_PARTITION, build_sample_scenario

PACKAGE_DIR = Path(__file__).resolve().parent


def _print_matrix(title: str, result: GroupingResult, mat: np.ndarray, fmt: str) -> None:
    print(f"\n{title}")
    print("      " + "".join(f"{'场景' + s:>10}" for s in result.scene_ids))
    for i, rid in enumerate(result.red_ids):
        assigned = result.scene_ids.index(result.scene_of(rid))
        cells = ""
        for j in range(mat.shape[1]):
            v = mat[i, j]
            text = "inf" if not np.isfinite(v) else format(v, fmt)
            cells += f"{text + ('*' if j == assigned else ' '):>10}"
        print(f"{rid:>5} {cells}")


def _print_summary(result: GroupingResult) -> None:
    print("=" * 60)
    print("红方分组结果（拍卖 + 偏好联盟博弈精化）")
    for sid, ids in result.partition.items():
        print(f"  场景{sid}（{len(ids)} 颗）：{', '.join(ids)}")
    print(f"与期望分组一致：{result.partition == EXPECTED_PARTITION}")
    _print_matrix("个体效用矩阵 u_ij（* 为最终分配）", result, result.utility, ".3f")
    _print_matrix("到达时间 T_ij / s（inf = 预算内不可达）", result, result.arrival_time, ".0f")
    _print_matrix("速度增量 Δv_ij / (m/s)", result, result.delta_v, ".1f")
    print(f"\n拍卖：拓扑={result.auction.topology}，轮数={len(result.auction.rounds)}，"
          f"收敛={result.auction.converged}，Φ={result.potential_auction:.4f}")
    print(f"联盟博弈：交换次数={len(result.coalition.swaps)}，收敛={result.coalition.converged}，"
          f"Φ_final={result.potential_final:.4f}")
    comp = result.comparison
    if comp is not None:
        print(f"穷举最优（共 {comp.n_partitions} 种划分）：Φ*={comp.optimal_potential:.4f}，"
              f"差距={comp.gap_to_optimal:.6f}，与最优为同一划分：{comp.same_as_optimal}")
        print(f"贪心基线：Φ={comp.greedy_potential:.4f}，差距={comp.greedy_gap:.4f}，"
              f"划分={comp.greedy_partition}")


def run_demo(output_dir: Path | None = None, make_figures: bool = True) -> GroupingResult:
    out = Path(output_dir) if output_dir else PACKAGE_DIR / "outputs"
    out.mkdir(parents=True, exist_ok=True)

    sample_path = PACKAGE_DIR / "sample_input.json"
    save_input(sample_path, build_sample_scenario())
    scenario, config = load_input(sample_path)  # 走一遍 JSON，确保输入接口可用

    result = generate_grouping(scenario.reds, scenario.targets, scenario.scenes, config)
    _print_summary(result)
    save_result(out / "grouping_result.json", result)

    if make_figures:
        from . import visualization as viz  # 延迟导入：只出结果时不依赖 matplotlib

        caps = [s.capacity for s in scenario.scenes]
        auctions = {
            topo: run_auction(result.utility, caps, AuctionConfig(topology=topo))
            for topo in ("full", "ring")
        }
        dynamics = ClohessyWiltshireModel(config.dynamics)
        viz.plot_scenario_grouping(scenario, result, out / "fig1_scenario_grouping.png")
        viz.plot_utility_heatmap(result, [s.name for s in scenario.scenes], out / "fig2_utility_heatmap.png")
        viz.plot_convergence(result, auctions, out / "fig3_convergence.png")
        viz.plot_trajectories(scenario, result, dynamics, out / "fig4_trajectories.png")
        viz.plot_algorithm_flow(out / "fig5_algorithm_flow.png")
        print(f"\n图与 JSON 已输出到：{out}")
    return result


def run_song_demo(output_dir: Path | None = None, make_figures: bool = True) -> GroupingResult:
    """用宋同学场景文件中的真实红蓝初始状态做分组（红星池按文件顺序编号 R01–R10）。"""
    from .song_adapter import (
        load_song_scenarios, origin_partition, song_grouping_config, to_frame_interface,
    )

    out = Path(output_dir) if output_dir else PACKAGE_DIR / "outputs_song"
    out.mkdir(parents=True, exist_ok=True)
    pool = load_song_scenarios()
    scenario, config = pool.scenario, song_grouping_config()
    result = generate_grouping(scenario.reds, scenario.targets, scenario.scenes, config)
    _print_summary(result)
    print("各组红星的原始出处（应只含本场景）：", origin_partition(pool, result))
    save_result(out / "grouping_result.json", result)
    save_input(out / "input_from_song_scenarios.json", scenario, config)
    import json

    (out / "grouping_for_song_frame.json").write_text(
        json.dumps(to_frame_interface(result), ensure_ascii=False, indent=2), encoding="utf-8")

    if make_figures:
        from . import visualization as viz

        caps = [s.capacity for s in scenario.scenes]
        auctions = {t: run_auction(result.utility, caps, AuctionConfig(topology=t)) for t in ("full", "ring")}
        dynamics = ClohessyWiltshireModel(config.dynamics)
        viz.plot_scenario_grouping(scenario, result, out / "fig1_scenario_grouping.png")
        viz.plot_utility_heatmap(result, [s.name for s in scenario.scenes], out / "fig2_utility_heatmap.png")
        viz.plot_convergence(result, auctions, out / "fig3_convergence.png")
        viz.plot_trajectories(scenario, result, dynamics, out / "fig4_trajectories.png")
        viz.plot_algorithm_flow(out / "fig5_algorithm_flow.png")
        print(f"\n图与 JSON 已输出到：{out}")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="红方卫星 4/3/3 分组分配演示")
    parser.add_argument("--out", type=Path, default=None, help="输出目录（默认 outputs/ 或 outputs_song/）")
    parser.add_argument("--no-figs", action="store_true", help="只计算，不生成图片")
    parser.add_argument("--song", action="store_true", help="使用宋同学场景文件中的初始状态")
    args = parser.parse_args(argv)
    (run_song_demo if args.song else run_demo)(args.out, make_figures=not args.no_figs)


if __name__ == "__main__":
    main()
