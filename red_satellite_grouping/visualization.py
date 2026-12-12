"""可视化：五张图（matplotlib，Agg 后端，中文字体）。"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无头后端，不需要显示器
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

from .auction import AuctionResult  # noqa: E402
from .dynamics import DynamicsModel  # noqa: E402
from .grouping import GroupingResult  # noqa: E402
from .models import Scenario  # noqa: E402

SCENE_COLORS = ["#d62728", "#ff7f0e", "#9467bd", "#2ca02c"]  # 红星按所属分组着色
BLUE = "#1f77b4"
TOPO_NAMES = {"full": "全连接", "ring": "环形"}
FONT_CANDIDATES = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Noto Sans SC"]


def setup_chinese_font() -> str | None:
    """优先使用系统已装的中文字体；全都没有时给出警告（图中文字会变成方块）。"""
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = [f for f in FONT_CANDIDATES if f in available]
    if chosen:
        plt.rcParams["font.sans-serif"] = chosen + list(plt.rcParams["font.sans-serif"])
    else:
        warnings.warn("未找到中文字体，图中中文可能显示为方块")
    plt.rcParams["axes.unicode_minus"] = False  # 否则负号在中文字体下显示为方块
    return chosen[0] if chosen else None


def _save(fig: plt.Figure, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _color(j: int) -> str:
    return SCENE_COLORS[j % len(SCENE_COLORS)]


# ----------------------------------------------------------------------
# 图1：场景分组总览
# ----------------------------------------------------------------------
def plot_scenario_grouping(scenario: Scenario, result: GroupingResult, path: str | Path) -> None:
    setup_chinese_font()
    reds = {r.sat_id: r for r in scenario.reds}
    targets = {t.target_id: t for t in scenario.targets}
    n_rows = len(scenario.scenes)
    fig, axes = plt.subplots(n_rows, 1, figsize=(11, 3.7 * n_rows))
    axes = np.atleast_1d(axes)
    for j, (scene, ax) in enumerate(zip(scenario.scenes, axes)):
        members = [reds[i] for i in result.partition[scene.scene_id]]
        defenders = [d for d in scenario.defenders if d.scene_id == scene.scene_id]
        target = targets[scene.target_id]
        _draw_scene_row(ax, j, scene.scene_id, scene.name, target, members, defenders)
    summary = "；".join(f"场景{sid}：{'、'.join(ids)}" for sid, ids in result.partition.items())
    fig.suptitle(f"红方星群分组结果  {summary}", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, path)


def _draw_scene_row(ax, j, scene_id, name, target, members, defenders) -> None:
    color = _color(j)
    pts = [(r.position[1] / 1e3, r.position[0] / 1e3) for r in members]
    pts += [(d.position[1] / 1e3, d.position[0] / 1e3) for d in defenders]
    pts.append((target.position[1] / 1e3, target.position[0] / 1e3))
    ys, xs = [p[0] for p in pts], [p[1] for p in pts]
    span = max(max(ys) - min(ys), 1.0)
    max_speed = max([np.linalg.norm(r.velocity) for r in members] + [np.linalg.norm(target.velocity), 1.0])
    k = 0.12 * span / max_speed  # 箭头长度：最快的约占横轴跨度 12%

    if defenders:
        ax.scatter([d.position[1] / 1e3 for d in defenders], [d.position[0] / 1e3 for d in defenders],
                   marker="h", s=140, c=BLUE, edgecolors="k", zorder=3, label="蓝方普通防御星（示意位置）")
        for d in defenders:
            ax.annotate(d.defender_id, (d.position[1] / 1e3, d.position[0] / 1e3),
                        textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9, color=BLUE)
    ax.scatter([target.position[1] / 1e3], [target.position[0] / 1e3], marker="*", s=420,
               c="#08519c", edgecolors="k", zorder=4, label=f"蓝方高价值目标 {target.target_id}")
    ax.annotate(target.target_id, (target.position[1] / 1e3, target.position[0] / 1e3),
                textcoords="offset points", xytext=(0, 14), ha="center", fontsize=10, fontweight="bold")
    if np.linalg.norm(target.velocity) > 1e-6:
        ax.annotate("", xy=(target.position[1] / 1e3 + target.velocity[1] * k,
                            target.position[0] / 1e3 + target.velocity[0] * k),
                    xytext=(target.position[1] / 1e3, target.position[0] / 1e3),
                    arrowprops=dict(arrowstyle="->", color="#08519c", lw=1.8))
    if members:
        ax.scatter([r.position[1] / 1e3 for r in members], [r.position[0] / 1e3 for r in members],
                   marker="o", s=100, c=color, edgecolors="k", zorder=3, label="红方攻击星")
    for r in members:
        y, x = r.position[1] / 1e3, r.position[0] / 1e3
        ax.annotate(r.sat_id, (y, x), textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=10, color=color, fontweight="bold")
        ax.annotate("", xy=(y + r.velocity[1] * k, x + r.velocity[0] * k), xytext=(y, x),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.6))
    ax.set_xlim(min(ys) - 0.08 * span - 1, max(ys) + 0.15 * span + 1)
    ax.set_ylim(min(xs) - 3, max(xs) + 3)
    ax.set_xlabel("沿迹方向 y / km")
    ax.set_ylabel("径向 x / km")
    ax.set_title(f"场景{scene_id}（{name}）：{'、'.join(r.sat_id for r in members)}（共 {len(members)} 颗）",
                 loc="left", fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8, ncol=3)


# ----------------------------------------------------------------------
# 图2：效用热力图
# ----------------------------------------------------------------------
def plot_utility_heatmap(result: GroupingResult, scene_names: list[str], path: str | Path) -> None:
    setup_chinese_font()
    u = result.utility
    fig, ax = plt.subplots(figsize=(7.5, 7))
    im = ax.imshow(u, cmap="YlGnBu", aspect="auto")
    for i, rid in enumerate(result.red_ids):
        for j in range(u.shape[1]):
            ax.text(j, i, f"{u[i, j]:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if im.norm(u[i, j]) > 0.6 else "black")
        j_assigned = result.scene_ids.index(result.scene_of(rid))
        ax.add_patch(Rectangle((j_assigned - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#d62728", lw=3))
    ax.set_xticks(range(u.shape[1]))
    ax.set_xticklabels([f"场景{s}\n{n}" for s, n in zip(result.scene_ids, scene_names)])
    ax.set_yticks(range(u.shape[0]))
    ax.set_yticklabels(result.red_ids)
    ax.set_title("个体效用 u_ij 热力图（红框 = 最终分配）")
    fig.colorbar(im, ax=ax, label="个体效用 u_ij")
    _save(fig, path)


# ----------------------------------------------------------------------
# 图3：收敛曲线
# ----------------------------------------------------------------------
def plot_convergence(
    result: GroupingResult, auctions: dict[str, AuctionResult], path: str | Path
) -> None:
    setup_chinese_font()
    n = len(result.red_ids)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    styles = {"full": ("o-", "#1f77b4"), "ring": ("s--", "#ff7f0e")}
    for topo, res in auctions.items():
        fmt, col = styles.get(topo, ("^-", "#2ca02c"))
        rounds = [0] + [r.round_index for r in res.rounds]
        label = TOPO_NAMES.get(topo, topo)
        axes[0].plot(rounds, [0] + [r.n_assigned for r in res.rounds], fmt, color=col, label=label)
        axes[1].plot(rounds, [res.rounds[0].n_disagreements] + [r.n_disagreements for r in res.rounds],
                     fmt, color=col, label=label)
    axes[0].axhline(n, color="gray", ls=":", label=f"红星总数 {n}")
    axes[0].set(title="拍卖：每轮已分配红星数", xlabel="拍卖轮次", ylabel="已分配数量", ylim=(0, n + 1))
    axes[1].set(title="拍卖：视图分歧条目数（0 = 视图一致）", xlabel="拍卖轮次", ylabel="分歧条目数")
    for ax in axes[:2]:
        ax.legend()
        ax.grid(alpha=0.3)
        ax.xaxis.get_major_locator().set_params(integer=True)

    trace = result.coalition.potential_trace
    axes[2].plot(range(len(trace)), trace, "o-", color="#2ca02c", label="联盟博弈 Φ")
    lows, highs = [min(trace)], [max(trace)]
    if result.comparison is not None:
        opt = result.comparison.optimal_potential
        axes[2].axhline(opt, color="#d62728", ls="--", label=f"穷举最优 Φ* = {opt:.3f}")
        lows.append(opt)
        highs.append(opt)
    axes[2].set_ylim(min(lows) - 0.5, max(highs) + 0.5)
    axes[2].set(title="联盟博弈：势函数 Φ 随交换迭代", xlabel="交换迭代次数（0 = 拍卖初解）", ylabel="Φ")
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    axes[2].xaxis.get_major_locator().set_params(integer=True)
    fig.tight_layout()
    _save(fig, path)


# ----------------------------------------------------------------------
# 图4：CW 转移轨迹
# ----------------------------------------------------------------------
def plot_trajectories(
    scenario: Scenario, result: GroupingResult, dynamics: DynamicsModel, path: str | Path
) -> None:
    setup_chinese_font()
    reds = {r.sat_id: r for r in scenario.reds}
    targets = {t.target_id: t for t in scenario.targets}
    n = len(scenario.scenes)
    fig, axes = plt.subplots(1, n, figsize=(6.2 * n, 5.6))
    axes = np.atleast_1d(axes)
    for j, (scene, ax) in enumerate(zip(scenario.scenes, axes)):
        color = _color(j)
        target = targets[scene.target_id]
        for rid in result.partition[scene.scene_id]:
            red = reds[rid]
            t_arr = result.arrival_time[result.red_ids.index(rid), j]
            if not np.isfinite(t_arr):
                ax.text(0.02, 0.02, f"{rid} 在燃料预算内不可达", transform=ax.transAxes, fontsize=9, color="gray")
                continue
            _, rt, tt = dynamics.simulate_transfer(red, target, float(t_arr))
            ax.plot(rt[:, 1] / 1e3, rt[:, 0] / 1e3, color=color, lw=1.8)
            ax.plot(tt[:, 1] / 1e3, tt[:, 0] / 1e3, "--", color="#08519c", lw=1.2, alpha=0.5)
            ax.scatter(rt[0, 1] / 1e3, rt[0, 0] / 1e3, marker="o", s=70, c=color, edgecolors="k", zorder=3)
            ax.scatter(rt[-1, 1] / 1e3, rt[-1, 0] / 1e3, marker="X", s=100, c=color, edgecolors="k", zorder=3)
            ax.annotate(f"{rid} (T={t_arr:.0f}s)", (rt[0, 1] / 1e3, rt[0, 0] / 1e3),
                        textcoords="offset points", xytext=(4, 8), fontsize=9, color=color)
        ax.scatter(target.position[1] / 1e3, target.position[0] / 1e3, marker="*", s=380,
                   c="#08519c", edgecolors="k", zorder=4, label=f"目标 {target.target_id} 初始位置")
        ax.plot([], [], "--", color="#08519c", alpha=0.5, label="目标轨迹")
        ax.scatter([], [], marker="o", c="gray", label="红星起点")
        ax.scatter([], [], marker="X", c="gray", label="拦截点（终点）")
        ax.set_title(f"场景{scene.scene_id}（{scene.name}）CW 转移轨迹")
        ax.set_xlabel("沿迹方向 y / km")
        ax.set_ylabel("径向 x / km")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="best")
    fig.suptitle("红星到其分配目标的 CW 两脉冲转移（LVLH x-y 平面）", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, path)


# ----------------------------------------------------------------------
# 图5：算法逻辑流程图
# ----------------------------------------------------------------------
_FLOW_STEPS = [
    ("输入：红方初始状态与场景设置", "红星位置/速度/燃料 Δv 预算；高价值目标 H1/H2/H3；场景容量 4/3/3"),
    ("时间最优代价", "CW 状态转移矩阵 + 两脉冲转移 → 最短到达时间 T_ij 与速度增量 Δv_ij"),
    ("个体特征与偏好", "距离 ρ、闭合速度 v_c、航向对齐度 κ、前后位置 → 场景匹配度 m_j(i) → 个体效用 u_ij"),
    ("联盟价值", "V_j(S) = Σ u_ij − λ·σ_T(S)/T_ref ；势函数 Φ(π) = Σ_j V_j(S_j)"),
    ("一致性拍卖（CBBA 风格）", "竞标 → 邻居视图合并 → 被挤出者释放；直到视图一致且全部分配 → 初始划分"),
    ("偏好联盟博弈精化", "成对交换，Φ 严格增大才接受；有限步收敛到交换稳定划分"),
    ("输出：4/3/3 分组", "场景A / 场景B / 场景C 的红星编号；并与穷举最优、贪心基线对比"),
]
_FLOW_COLORS = ["#e3f2fd", "#e8f5e9", "#fff8e1", "#fce4ec", "#ede7f6", "#e0f7fa", "#e3f2fd"]


def plot_algorithm_flow(path: str | Path) -> None:
    setup_chinese_font()
    fig, ax = plt.subplots(figsize=(9, 13))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14)
    ax.axis("off")
    box_h, gap, top = 1.35, 0.6, 13.6
    for k, (title, detail) in enumerate(_FLOW_STEPS):
        y_top = top - k * (box_h + gap)
        ax.add_patch(FancyBboxPatch(
            (1.0, y_top - box_h), 7.6, box_h, boxstyle="round,pad=0.02,rounding_size=0.15",
            fc=_FLOW_COLORS[k], ec="#37474f", lw=1.5))
        ax.text(4.8, y_top - 0.42, f"{k + 1}. {title}", ha="center", va="center", fontsize=13, fontweight="bold")
        ax.text(4.8, y_top - 0.95, detail, ha="center", va="center", fontsize=8.5)
        if k < len(_FLOW_STEPS) - 1:
            ax.annotate("", xy=(4.8, y_top - box_h - gap + 0.02), xytext=(4.8, y_top - box_h),
                        arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#37474f"))
    for k, text in ((4, "迭代至\n视图一致"), (5, "迭代至\n无改进交换")):
        y_mid = top - k * (box_h + gap) - box_h / 2
        ax.annotate("", xy=(8.65, y_mid + 0.25), xytext=(8.65, y_mid - 0.25),
                    arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=-1.6", lw=1.4, color="#c62828"))
        ax.text(9.0, y_mid, text, ha="left", va="center", fontsize=8, color="#c62828")
    ax.set_title("红方星群分组分配算法逻辑流程", fontsize=15, fontweight="bold")
    _save(fig, path)
